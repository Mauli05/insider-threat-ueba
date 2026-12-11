"""Ranking metrics for insider detection (analysts can only review K users per day)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def label_user_days(scores: pd.DataFrame, answers: pd.DataFrame) -> pd.Series:
    y = pd.Series(0, index=scores.index)
    for _, a in answers.iterrows():
        m = (scores["user"] == a["user"]) & scores["day"].between(a["start"], a["end"])
        y[m] = 1
    return y


def ranking_metrics(scores: pd.DataFrame, answers: pd.DataFrame, ks=(5, 10, 20), risk_col: str = "risk") -> dict:
    insiders = set(answers["user"])
    y = label_user_days(scores, answers)
    res = {"n_insiders": len(insiders),
           "user_day_roc_auc": float(roc_auc_score(y, scores[risk_col])) if y.nunique() > 1 else None}
    # user level: rank users by their peak risk over the evaluation period
    peak = scores.groupby("user")[risk_col].max().sort_values(ascending=False)
    for k in ks:
        top = set(peak.index[:k])
        res[f"precision@{k}"] = len(top & insiders) / k
        res[f"recall@{k}"] = len(top & insiders) / max(len(insiders), 1)
    # time-to-detect: first day an insider appears in the daily top-K ranking after the scenario starts
    k = ks[0]
    daily_rank = scores.groupby("day")[risk_col].rank(ascending=False, method="first")
    in_top = scores[(daily_rank <= k) & (scores[risk_col] > 0.05)]   # must actually carry risk
    ttd = {}
    for _, a in answers.iterrows():
        hits = in_top[(in_top["user"] == a["user"]) & (in_top["day"] >= a["start"])]
        ttd[a["user"]] = int((hits["day"].min() - a["start"]).days) if len(hits) else None
    res[f"days_to_detect_top{k}"] = ttd
    res[f"share_detected_within_7_days_top{k}"] = float(np.mean([v is not None and v <= 7 for v in ttd.values()])) if ttd else 0.0
    res["user_ranking"] = [{"user": u, "peak_risk": round(float(r), 3), "insider": u in insiders}
                           for u, r in peak.head(20).items()]
    return res
