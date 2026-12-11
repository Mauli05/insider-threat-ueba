"""Score NEW logs with the trained detectors (no refitting) and manage analyst feedback.

    python -m src.predict --data data/sample --top 10
"""
from __future__ import annotations

import argparse
from datetime import datetime

import joblib
import pandas as pd

from . import config
from .features import explain_row
from .models import risk_scores, rule_boosts
from .train import build_features


def score(data_dir, bundle_path=config.BUNDLE_PATH, chunksize=None) -> pd.DataFrame:
    b = joblib.load(bundle_path)
    feat = build_features(data_dir, chunksize)
    s = b["ensemble"].score(feat[b["columns"]])
    feat = pd.concat([feat, s], axis=1)
    feat["risk"] = risk_scores(feat) + rule_boosts(feat)
    feat["reasons"] = [" | ".join(explain_row(r)) for _, r in feat.iterrows()]
    return feat


def top_users(scores: pd.DataFrame, k: int = 10, day=None) -> pd.DataFrame:
    """Riskiest users on a given day (default: latest day in the data)."""
    day = pd.Timestamp(day) if day is not None else scores["day"].max()
    d = scores[scores["day"] == day].sort_values("risk", ascending=False).head(k)
    return d[["user", "role", "day", "risk", "ensemble", "reasons"]]


def load_scores() -> pd.DataFrame:
    df = pd.read_csv(config.SCORES_PATH, parse_dates=["day"])
    df["reasons"] = df["reasons"].fillna("")
    return df


def record_feedback(user: str, day: str, verdict: str, analyst: str = "analyst", note: str = "") -> None:
    """Analyst verdicts (true/false positive) become labels for a supervised re-ranker later."""
    row = pd.DataFrame([{"user": user, "day": day, "verdict": verdict, "analyst": analyst, "note": note,
                         "recorded_at": datetime.now().isoformat(timespec="seconds")}])
    config.REPORTS_DIR.mkdir(exist_ok=True)
    row.to_csv(config.FEEDBACK_PATH, mode="a", header=not config.FEEDBACK_PATH.exists(), index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_SAMPLE))
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--day", default=None, help="YYYY-MM-DD (default: last day)")
    args = ap.parse_args()
    sc = score(args.data)
    peak = sc.groupby("user")["risk"].max().sort_values(ascending=False).head(args.top)
    print("Peak risk over the whole period:\n", peak.round(3).to_string())
    print("\nTop users on", args.day or sc["day"].max().date(), ":\n", top_users(sc, args.top, args.day).to_string(index=False))


if __name__ == "__main__":
    main()
