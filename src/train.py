"""UEBA pipeline: logs -> user-day features -> baselines -> anomaly ensemble -> risk -> evaluation.

    python -m src.train                              # bundled CERT-format sample
    python -m src.train --data data/raw/r4.2 --chunksize 2000000
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import joblib
import numpy as np
import pandas as pd

from . import config
from .data import load_answers, load_ldap, load_logs
from .evaluate import ranking_metrics
from .features import add_deviations, build_user_day, explain_row, model_columns
from .models import AnomalyEnsemble, risk_scores, rule_boosts

log = logging.getLogger("ueba.train")


def build_features(data_dir, chunksize=None) -> pd.DataFrame:
    logs = load_logs(data_dir, chunksize)
    feat = build_user_day(logs)
    return add_deviations(feat, load_ldap(data_dir))


def run(data_dir=config.DATA_SAMPLE, chunksize=None, baseline_weeks=config.BASELINE_WEEKS,
        out_bundle=config.BUNDLE_PATH) -> dict:
    t0 = time.time()
    config.MODELS_DIR.mkdir(exist_ok=True)
    config.REPORTS_DIR.mkdir(exist_ok=True)
    feat = build_features(data_dir, chunksize)
    cols = model_columns(feat)

    cutoff = feat["day"].min() + pd.Timedelta(weeks=baseline_weeks)
    base = feat[feat["day"] < cutoff]
    log.info("baseline period < %s: %d user-days used to fit the detectors", cutoff.date(), len(base))
    ens = AnomalyEnsemble().fit(base[cols])

    s = ens.score(feat[cols])
    feat = pd.concat([feat, s], axis=1)
    feat["risk"] = risk_scores(feat) + rule_boosts(feat)
    feat["reasons"] = [" | ".join(explain_row(r)) for _, r in feat.iterrows()]

    answers = load_answers(data_dir)
    ev = feat[feat["day"] >= cutoff].reset_index(drop=True)
    metrics = ranking_metrics(ev, answers, config.TOP_K) if len(answers) else {}
    metrics.update({"baseline_cutoff": str(cutoff.date()), "n_user_days": int(len(feat)), "n_users": int(feat.user.nunique()),
                    "detectors": list(s.columns), "train_seconds": round(time.time() - t0, 1)})

    keep = ["user", "day", "role", *[c for c in cols if not c.endswith("_z")], "iforest", "lof", "autoencoder",
            "ensemble", "risk", "reasons"]
    feat[keep].to_csv(config.SCORES_PATH, index=False)
    joblib.dump({"ensemble": ens, "columns": cols, "baseline_cutoff": cutoff, "version": "1.0.0"}, out_bundle)
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    if metrics.get("n_insiders"):
        log.info("insiders=%d | precision@5=%.2f recall@5=%.2f | precision@10=%.2f recall@10=%.2f | user-day AUC=%.3f",
                 metrics["n_insiders"], metrics["precision@5"], metrics["recall@5"], metrics["precision@10"],
                 metrics["recall@10"], metrics["user_day_roc_auc"] or float("nan"))
        log.info("days to detect (top-5 daily list): %s", metrics["days_to_detect_top5"])
    log.info("scores -> %s | model -> %s (%.1fs)", config.SCORES_PATH, out_bundle, time.time() - t0)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(config.DATA_SAMPLE))
    ap.add_argument("--chunksize", type=int, default=None, help="read big CSVs in chunks (real CERT data)")
    ap.add_argument("--baseline-weeks", type=int, default=config.BASELINE_WEEKS)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    np.random.seed(config.RANDOM_STATE)
    run(args.data, args.chunksize, args.baseline_weeks)


if __name__ == "__main__":
    main()
