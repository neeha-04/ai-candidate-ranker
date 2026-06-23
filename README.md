# AI Candidate Ranker

An AI-powered candidate ranking system built for the India Runs Data & AI Challenge by Redrob x Hack2Skill.

## What it does
Ranks 100,000 candidates for a Senior AI Engineer role using semantic embeddings + multi-factor scoring — the way a great recruiter would, not just keyword matching.

## Approach
- **Semantic Similarity (35%)** — sentence-transformers (all-MiniLM-L6-v2) encodes the full JD and each candidate profile into vectors, cosine similarity computed
- **Must-Have Skill Match (25%)** — embeddings, vector DB, Python, evaluation frameworks
- **Behavioral Signals (15%)** — notice period, GitHub activity, response rate, profile completeness
- **Experience Fit (10%)** — ideal range 5–9 years
- **Nice-to-Have Skills (10%)** — LoRA, XGBoost, open-source contributions
- **Location Fit (5%)** — India metro cities preferred

## How to run
```bash
pip install -r requirements.txt
python ranker.py
```

## Dataset
Download `candidates.jsonl` and `job_description.docx` from the official competition page and place them in the `data/` folder.

## Output
`submission.csv` — Top 100 ranked candidates with rank, score, and reasoning.

## Tech Stack
Python, sentence-transformers, PyTorch, scikit-learn, python-docx, NumPy
