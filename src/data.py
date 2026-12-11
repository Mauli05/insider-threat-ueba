"""Load CERT r4.2-format logs (works for the real dataset and the bundled sample)."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)
DATE_FMT = "%m/%d/%Y %H:%M:%S"
USECOLS = {
    "logon": ["date", "user", "pc", "activity"],
    "device": ["date", "user", "pc", "activity"],
    "file": ["date", "user", "pc", "filename"],
    "email": ["date", "user", "pc", "to", "cc", "bcc", "size", "attachments"],
    "http": ["date", "user", "pc", "url"],
}


def _read(path: Path, cols: list[str], chunksize: int | None) -> pd.DataFrame:
    """Read a CERT CSV (optionally .gz); large files are read in chunks with only the needed columns."""
    if not path.exists() and path.with_suffix(".csv.gz").exists():
        path = path.with_suffix(".csv.gz")
    if chunksize:
        df = pd.concat(pd.read_csv(path, usecols=cols, chunksize=chunksize), ignore_index=True)
    else:
        df = pd.read_csv(path, usecols=cols)
    df["date"] = pd.to_datetime(df["date"], format=DATE_FMT)
    return df


def load_logs(folder: str | Path, chunksize: int | None = None) -> dict[str, pd.DataFrame]:
    folder = Path(folder)
    logs = {}
    for name, cols in USECOLS.items():
        p = folder / f"{name}.csv"
        if not p.exists() and not p.with_suffix(".csv.gz").exists():
            log.warning("missing %s - features from it will be zero", p.name)
            logs[name] = pd.DataFrame(columns=cols)
            continue
        logs[name] = _read(p, cols, chunksize)
        log.info("loaded %-10s %9d rows", p.name, len(logs[name]))
    return logs


def load_ldap(folder: str | Path) -> pd.DataFrame:
    """Latest LDAP snapshot: user_id -> role, department."""
    files = sorted((Path(folder) / "LDAP").glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=["user", "role", "department"])
    df = pd.read_csv(files[-1])
    return df.rename(columns={"user_id": "user"})[["user", "role", "department"]]


def load_answers(folder: str | Path) -> pd.DataFrame:
    """Ground-truth insiders (evaluation only - never use as a feature)."""
    p = Path(folder) / "answers" / "insiders.csv"
    if not p.exists():
        return pd.DataFrame(columns=["user", "scenario", "start", "end"])
    a = pd.read_csv(p)
    a["start"] = pd.to_datetime(a["start"], format=DATE_FMT).dt.normalize()
    a["end"] = pd.to_datetime(a["end"], format=DATE_FMT).dt.normalize()
    return a[["user", "scenario", "start", "end"]]
