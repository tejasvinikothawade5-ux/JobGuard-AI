"""
recommender.py
----------------
Content-based job recommendation engine.

Matches a job seeker's profile (skills + preferred role/location) against
the sample job listings pool (model/job_listings.csv) using TF-IDF +
cosine similarity over skills/title/description text, boosted by a
location preference match.

Every candidate listing is also passed through the SAME fraud-detection
pipeline used on the Analyze page (feature_engineering + the trained
model), so recommendations are automatically screened: listings with a
high fraud risk score are excluded from what's shown to the job seeker,
with a note about how many were filtered out.
"""

import csv
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HERE = os.path.dirname(os.path.abspath(__file__))
LISTINGS_PATH = os.path.join(HERE, "model", "job_listings.csv")

RISK_EXCLUDE_THRESHOLD = 60  # listings scoring >= this on the fraud model are hidden

_listings_rows = None
_vectorizer = None
_listing_vectors = None


def _load_listings():
    global _listings_rows, _vectorizer, _listing_vectors
    if _listings_rows is not None:
        return
    if not os.path.exists(LISTINGS_PATH):
        raise FileNotFoundError(
            "job_listings.csv not found. Run `python model/job_listings_generator.py` first."
        )
    with open(LISTINGS_PATH, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = [{k: (v or "") for k, v in row.items()} for row in reader]

    corpus = [
        f"{r.get('title', '')} {r.get('skills', '')} {r.get('description', '')}"
        for r in rows
    ]
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform(corpus)

    _listings_rows = rows
    _vectorizer = vectorizer
    _listing_vectors = vectors


def recommend_jobs(skills: str, preferred_role: str, preferred_location: str,
                    predict_fn, top_n: int = 6):
    """
    skills, preferred_role, preferred_location: from the user's profile
    predict_fn: the app's predict_job(title, description, company_profile,
                requirements, url) function, used to screen each candidate
                for fraud risk before it's shown.
    Returns: (recommendations: list[dict], screened_out_count: int)
    """
    _load_listings()

    query_text = f"{skills} {preferred_role}".strip()
    if not query_text:
        return [], 0

    query_vec = _vectorizer.transform([query_text])
    sims = cosine_similarity(query_vec, _listing_vectors).flatten()

    pref_loc = (preferred_location or "").strip().lower()
    scored = []
    for idx, row in enumerate(_listings_rows):
        score = float(sims[idx])
        row_loc = row.get("location", "").strip().lower()
        if pref_loc and pref_loc != "remote" and row_loc == pref_loc:
            score += 0.15
        elif pref_loc == "remote" and row_loc == "remote":
            score += 0.15
        scored.append((score, idx, row))

    # Stable descending sort by match_score (preserving CSV order on ties)
    scored.sort(key=lambda item: (-item[0], item[1]))
    candidates = scored[:top_n * 3]  # take a wider pool, then screen for fraud

    results = []
    screened_out = 0
    for match_score, _, row in candidates:
        if match_score <= 0:
            continue
        fraud_result = predict_fn(
            title=row.get("title", ""),
            description=row.get("description", ""),
            company_profile=row.get("company_profile", ""),
            requirements=row.get("requirements", ""),
            url=row.get("url", ""),
        )
        if fraud_result["risk_score"] >= RISK_EXCLUDE_THRESHOLD:
            screened_out += 1
            continue

        results.append({
            "title": row.get("title", ""),
            "company": row.get("company", ""),
            "location": row.get("location", ""),
            "skills": row.get("skills", ""),
            "description": row.get("description", ""),
            "url": row.get("url", ""),
            "match_score": round(min(match_score, 1.0) * 100, 1),
            "risk_score": fraud_result["risk_score"],
            "risk_level": fraud_result["risk_level"],
        })
        if len(results) >= top_n:
            break

    return results, screened_out


def get_listing(title, company):
    """Look up one listing from the pool (used so the server -- not the browser -- decides a job's risk score)."""
    _load_listings()
    for row in _listings_rows:
        if row.get("title") == title and row.get("company") == company:
            return dict(row)
    return None
