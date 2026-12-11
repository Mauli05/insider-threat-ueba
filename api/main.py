"""Read-only API over the latest UEBA scores (for SIEM / SOAR integration).

Run: uvicorn api.main:app --port 8000
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.predict import load_scores, record_feedback, top_users  # noqa: E402

app = FastAPI(title="UEBA Risk API", version="1.0.0")


@lru_cache(maxsize=1)
def scores():
    if not config.SCORES_PATH.exists():
        raise HTTPException(503, "No scores yet. Run: python -m src.train")
    return load_scores()


@app.get("/health")
def health():
    return {"status": "ok", "scores_available": config.SCORES_PATH.exists()}


@app.get("/risk/top")
def risk_top(k: int = 10, day: str | None = None):
    return top_users(scores(), k, day).assign(day=lambda d: d["day"].astype(str)).to_dict(orient="records")


@app.get("/risk/user/{user}")
def risk_user(user: str, last_days: int = 30):
    d = scores()[scores()["user"] == user].tail(last_days)
    if d.empty:
        raise HTTPException(404, "unknown user")
    return d[["day", "risk", "ensemble", "reasons"]].assign(day=lambda x: x["day"].astype(str)).to_dict(orient="records")


class Feedback(BaseModel):
    user: str
    day: str
    verdict: str
    note: str = ""


@app.post("/feedback")
def feedback(fb: Feedback):
    record_feedback(fb.user, fb.day, fb.verdict, note=fb.note)
    return {"saved": True}
