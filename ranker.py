#!/usr/bin/env python3
"""
AI Candidate Ranker
Ranks candidates for a Senior AI Engineer role using:
- Semantic similarity (sentence-transformers embeddings)
- Skill matching (must-have vs nice-to-have)
- Experience signals (years, recency, company type)
- Behavioral signals (redrob platform data)
"""

import json
import csv
import re
from pathlib import Path
from tqdm import tqdm
import numpy as np
from docx import Document
from sentence_transformers import SentenceTransformer, util

# ── CONFIG ──────────────────────────────────────────────────────────────────
CANDIDATES_FILE = "data/candidates.jsonl"
JD_FILE         = "data/job_description.docx"
OUTPUT_FILE     = "submission.csv"
TOP_N           = 100      # submit top 100 candidates

# Must-have skills from the JD (exact + synonyms)
MUST_HAVE_SKILLS = [
    "embeddings", "sentence-transformers", "vector database", "vector search",
    "pinecone", "weaviate", "qdrant", "milvus", "faiss", "opensearch",
    "elasticsearch", "semantic search", "hybrid search", "retrieval",
    "ranking", "python", "ndcg", "mrr", "evaluation", "a/b testing",
    "information retrieval", "nlp", "llm", "large language model",
    "transformer", "bert", "openai", "bge", "e5"
]

# Nice-to-have skills
NICE_TO_HAVE_SKILLS = [
    "lora", "qlora", "peft", "fine-tuning", "xgboost", "learning-to-rank",
    "distributed systems", "mlops", "kubernetes", "fastapi", "pytorch",
    "tensorflow", "open-source", "github", "hr tech", "marketplace"
]

# Red flags (consulting-only, CV-only roles, etc.)
DISQUALIFIER_COMPANIES = [
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "tata consultancy"
]


# ── LOAD JD ─────────────────────────────────────────────────────────────────
def load_job_description(path: str) -> str:
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


# ── SCORING FUNCTIONS ────────────────────────────────────────────────────────

def score_skills(candidate: dict) -> tuple[float, float]:
    """Returns (must_have_score 0-1, nice_to_have_score 0-1)"""
    skill_text = " ".join(
        s["name"].lower() for s in candidate.get("skills", [])
    )
    # Also check career descriptions
    career_text = " ".join(
        r["description"].lower() for r in candidate.get("career_history", [])
    )
    all_text = skill_text + " " + career_text

    must_hits = sum(1 for s in MUST_HAVE_SKILLS if s in all_text)
    nice_hits  = sum(1 for s in NICE_TO_HAVE_SKILLS if s in all_text)

    must_score = min(must_hits / len(MUST_HAVE_SKILLS), 1.0)
    nice_score = min(nice_hits / len(NICE_TO_HAVE_SKILLS), 1.0)
    return must_score, nice_score


def score_experience(candidate: dict) -> float:
    """Score based on years of experience (ideal: 5-9 yrs = 1.0)"""
    yoe = candidate["profile"].get("years_of_experience", 0)
    if 5 <= yoe <= 9:
        return 1.0
    elif 4 <= yoe < 5 or 9 < yoe <= 12:
        return 0.8
    elif 3 <= yoe < 4 or 12 < yoe <= 15:
        return 0.6
    else:
        return 0.4


def score_company_quality(candidate: dict) -> float:
    """Penalize candidates from only-consulting backgrounds"""
    history = candidate.get("career_history", [])
    if not history:
        return 0.5

    all_companies = [r["company"].lower() for r in history]
    consulting_count = sum(
        1 for c in all_companies
        if any(d in c for d in DISQUALIFIER_COMPANIES)
    )
    if consulting_count == len(all_companies):
        return 0.1   # entire career at consulting firms
    elif consulting_count / len(all_companies) > 0.5:
        return 0.5
    else:
        return 1.0


def score_behavioral_signals(candidate: dict) -> float:
    """Score redrob platform signals"""
    sig = candidate.get("redrob_signals", {})

    scores = []
    # Open to work is a strong positive
    scores.append(1.0 if sig.get("open_to_work_flag") else 0.3)

    # Recruiter response rate (higher = more serious)
    scores.append(sig.get("recruiter_response_rate", 0.5))

    # Interview completion rate
    scores.append(sig.get("interview_completion_rate", 0.5))

    # Notice period (prefer ≤30 days)
    notice = sig.get("notice_period_days", 90)
    if notice <= 30:
        scores.append(1.0)
    elif notice <= 60:
        scores.append(0.7)
    else:
        scores.append(0.4)

    # GitHub activity (only if linked)
    gh = sig.get("github_activity_score", -1)
    if gh >= 0:
        scores.append(gh / 100)
    else:
        scores.append(0.3)   # no GitHub = mild negative

    # Profile completeness
    scores.append(sig.get("profile_completeness_score", 50) / 100)

    # Skill assessment scores (average of completed ones)
    assessments = sig.get("skill_assessment_scores", {})
    if assessments:
        avg_assessment = sum(assessments.values()) / len(assessments)
        scores.append(avg_assessment / 100)

    return sum(scores) / len(scores)


def score_location_fit(candidate: dict) -> float:
    """Prefer India-based candidates or willing-to-relocate"""
    sig = candidate.get("redrob_signals", {})
    country = candidate["profile"].get("country", "").lower()
    location = candidate["profile"].get("location", "").lower()

    india_cities = ["pune", "noida", "hyderabad", "mumbai", "delhi",
                    "bengaluru", "bangalore", "chennai", "gurugram"]

    if country == "india":
        if any(c in location for c in india_cities):
            return 1.0
        return 0.8
    elif sig.get("willing_to_relocate"):
        return 0.6
    else:
        return 0.3


# ── SEMANTIC SCORING ─────────────────────────────────────────────────────────

def build_candidate_text(candidate: dict) -> str:
    """Combine all candidate info into one text for embedding"""
    p = candidate["profile"]
    parts = [
        p.get("headline", ""),
        p.get("summary", ""),
        " ".join(s["name"] for s in candidate.get("skills", [])),
    ]
    for role in candidate.get("career_history", []):
        parts.append(f"{role['title']} at {role['company']}: {role['description']}")
    return " ".join(parts)


def compute_semantic_scores(jd_text: str, candidates: list) -> np.ndarray:
    """Compute cosine similarity between JD and each candidate profile"""
    print("Loading sentence-transformer model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")  # fast + good quality

    print("Encoding job description...")
    jd_embedding = model.encode(jd_text, convert_to_tensor=True)

    print("Encoding candidates (this may take a few minutes)...")
    texts = [build_candidate_text(c) for c in candidates]
    candidate_embeddings = model.encode(texts, convert_to_tensor=True,
                                        batch_size=64, show_progress_bar=True)

    similarities = util.cos_sim(jd_embedding, candidate_embeddings)[0]
    return similarities.cpu().numpy()


# ── MAIN SCORING ─────────────────────────────────────────────────────────────

def score_candidate(candidate: dict, semantic_score: float) -> tuple[float, str]:
    """
    Weighted composite score:
    - 35% semantic similarity (understands the full picture)
    - 25% must-have skill match
    - 15% behavioral signals
    - 10% experience fit
    - 10% company quality
    -  5% location fit
    """
    must_score, nice_score = score_skills(candidate)
    exp_score    = score_experience(candidate)
    company_score = score_company_quality(candidate)
    behavioral   = score_behavioral_signals(candidate)
    location     = score_location_fit(candidate)

    final = (
        0.35 * semantic_score +
        0.25 * must_score +
        0.10 * nice_score +
        0.15 * behavioral +
        0.10 * exp_score +
        0.05 * location +
        0.05 * company_score
    )

    p = candidate["profile"]
    sig = candidate.get("redrob_signals", {})
    reasoning = (
        f"{p['current_title']} with {p['years_of_experience']} yrs; "
        f"semantic={semantic_score:.2f}; "
        f"must-have skills={must_score:.2f}; "
        f"behavioral={behavioral:.2f}; "
        f"notice={sig.get('notice_period_days', '?')}d"
    )
    return round(float(final), 4), reasoning


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("Loading job description...")
    jd_text = load_job_description(JD_FILE)
    print(f"JD loaded: {len(jd_text)} chars")

    print("Loading candidates...")
    candidates = []
    with open(CANDIDATES_FILE, "r", encoding="utf-8") as f:
        for line in tqdm(f):
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    print(f"Loaded {len(candidates)} candidates")

    # Semantic similarity for all candidates
    semantic_scores = compute_semantic_scores(jd_text, candidates)

    # Score everyone
    print("Scoring candidates...")
    results = []
    for i, cand in enumerate(tqdm(candidates)):
        score, reason = score_candidate(cand, float(semantic_scores[i]))
        results.append({
            "candidate_id": cand["candidate_id"],
            "score": score,
            "reasoning": reason
        })

    # Sort by score descending, tie-break by candidate_id ascending
    results.sort(key=lambda x: (-x["score"], x["candidate_id"]))

    # Take top 100
    top = results[:TOP_N]

    # Write CSV
    print(f"Writing {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, row in enumerate(top, start=1):
            writer.writerow([
                row["candidate_id"],
                rank,
                row["score"],
                row["reasoning"]
            ])

    print(f"Done! Saved to {OUTPUT_FILE}")
    print("\nTop 5 candidates:")
    for r in top[:5]:
        print(f"  #{top.index(r)+1} {r['candidate_id']} — score {r['score']}")


if __name__ == "__main__":
    main()