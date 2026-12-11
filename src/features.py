"""User-day behavioural features + personal and peer-group baseline deviations."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config

log = logging.getLogger(__name__)

BASE_FEATURES = [
    "n_logons", "n_after_hours_logons", "first_logon_hour", "n_distinct_pcs", "n_other_pcs", "is_weekend",
    "n_usb", "n_usb_after_hours", "n_files_to_usb", "n_exe_zip_files",
    "n_emails", "n_external_recipients", "n_personal_recipients", "n_attachments", "max_recipients", "email_kb",
    "n_http", "n_job_site", "n_cloud_storage", "n_leak_hack",
]
DEVIATION_SOURCES = ["n_after_hours_logons", "n_other_pcs", "n_usb", "n_files_to_usb", "n_external_recipients",
                     "n_personal_recipients", "n_attachments", "max_recipients", "n_job_site", "n_cloud_storage",
                     "n_leak_hack", "first_logon_hour"]

READABLE = {
    "n_after_hours_logons": "after-hours logons", "n_other_pcs": "logons on other people's PCs",
    "n_usb": "USB connections", "n_files_to_usb": "files copied to removable media",
    "n_external_recipients": "emails to external recipients", "n_personal_recipients": "emails to personal webmail",
    "n_attachments": "email attachments", "max_recipients": "recipients in one email (mass mail)",
    "n_job_site": "job-site visits", "n_cloud_storage": "cloud-storage visits",
    "n_leak_hack": "leak / hacking-tool sites", "first_logon_hour": "first logon hour",
}


def _after_hours(ts: pd.Series) -> pd.Series:
    return (ts.dt.hour < config.WORK_START) | (ts.dt.hour >= config.WORK_END) | (ts.dt.weekday >= 5)


def _host(url: pd.Series) -> pd.Series:
    return url.astype(str).str.replace(r"^https?://", "", regex=True).str.split("/").str[0].str.lower()


def _count(df: pd.DataFrame, mask, name: str) -> pd.Series:
    return df[mask].groupby(["user", "day"]).size().rename(name)


def build_user_day(logs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per (user, day) with raw behavioural counts."""
    for df in logs.values():
        if len(df):
            df["day"] = df["date"].dt.normalize()
    lg, dv, fl, em, ht = (logs[k] for k in ("logon", "device", "file", "email", "http"))

    # primary PC = the PC a user logs on to most often
    on = lg[lg["activity"] == "Logon"].copy()
    primary = on.groupby("user")["pc"].agg(lambda s: s.value_counts().index[0])
    on["other_pc"] = on["pc"] != on["user"].map(primary)
    on["ah"] = _after_hours(on["date"])
    parts = [
        on.groupby(["user", "day"]).agg(n_logons=("pc", "size"), n_after_hours_logons=("ah", "sum"),
                                        first_logon_hour=("date", lambda s: s.min().hour + s.min().minute / 60),
                                        n_distinct_pcs=("pc", "nunique"), n_other_pcs=("other_pc", "sum")),
    ]
    if len(dv):
        con = dv[dv["activity"] == "Connect"].copy()
        con["ah"] = _after_hours(con["date"])
        parts.append(con.groupby(["user", "day"]).agg(n_usb=("pc", "size"), n_usb_after_hours=("ah", "sum")))
    if len(fl):
        fl = fl.assign(exe_zip=fl["filename"].astype(str).str.lower().str.contains(r"\.(?:exe|zip|rar|7z)$"))
        parts.append(fl.groupby(["user", "day"]).agg(n_files_to_usb=("filename", "size"), n_exe_zip_files=("exe_zip", "sum")))
    if len(em):
        rcpt = (em["to"].fillna("") + ";" + em["cc"].fillna("") + ";" + em["bcc"].fillna("")).str.lower()
        lists = rcpt.str.split(";").map(lambda xs: [x for x in xs if "@" in x])
        em = em.assign(
            n_rcpt=lists.map(len),
            ext=lists.map(lambda xs: sum(not x.endswith("@" + config.INTERNAL_DOMAIN) for x in xs)),
            pers=lists.map(lambda xs: sum(x.endswith(config.PERSONAL_MAIL) for x in xs)),
        )
        parts.append(em.groupby(["user", "day"]).agg(
            n_emails=("size", "size"), n_external_recipients=("ext", "sum"), n_personal_recipients=("pers", "sum"),
            n_attachments=("attachments", "sum"), max_recipients=("n_rcpt", "max"),
            email_kb=("size", lambda s: s.sum() / 1024)))
    if len(ht):
        host = _host(ht["url"])
        parts += [ht.groupby(["user", "day"]).size().rename("n_http"),
                  _count(ht, host.str.contains("|".join(map(lambda x: x.replace(".", r"\."), config.JOB_SITES))), "n_job_site"),
                  _count(ht, host.str.contains("|".join(map(lambda x: x.replace(".", r"\."), config.CLOUD_STORAGE))), "n_cloud_storage"),
                  _count(ht, host.str.contains("|".join(map(lambda x: x.replace(".", r"\."), config.LEAK_HACK))), "n_leak_hack")]
    feat = pd.concat(parts, axis=1).fillna(0)
    for c in BASE_FEATURES:
        if c not in feat.columns:
            feat[c] = 0.0
    feat = feat.reset_index().rename(columns={"level_0": "user", "level_1": "day"})
    feat["is_weekend"] = (feat["day"].dt.weekday >= 5).astype(int)
    feat["first_logon_hour"] = feat["first_logon_hour"].replace(0, np.nan)
    feat["first_logon_hour"] = feat["first_logon_hour"].fillna(feat.groupby("user")["first_logon_hour"].transform("median")).fillna(9)
    feat = feat.sort_values(["user", "day"]).reset_index(drop=True)
    log.info("user-day table: %d rows, %d users, %d days", len(feat), feat.user.nunique(), feat.day.nunique())
    return feat[["user", "day"] + BASE_FEATURES]


def add_deviations(feat: pd.DataFrame, ldap: pd.DataFrame | None = None) -> pd.DataFrame:
    """Personal z-score (vs. the user's own previous N active days) and peer z-score (vs. same role, same day)."""
    feat = feat.sort_values(["user", "day"]).reset_index(drop=True)
    if ldap is not None and len(ldap):
        feat = feat.merge(ldap[["user", "role"]], on="user", how="left")
    if "role" not in feat.columns:
        feat["role"] = "unknown"
    feat["role"] = feat["role"].fillna("unknown")
    g = feat.groupby("user")
    for c in DEVIATION_SOURCES:
        prev = g[c].shift(1)
        roll = prev.groupby(feat["user"]).rolling(config.ROLLING_DAYS, min_periods=5)
        mean = roll.mean().reset_index(level=0, drop=True)
        std = roll.std().reset_index(level=0, drop=True)
        # floor the std so a user who "never" does X gets a large but finite z-score the first time
        feat[f"{c}_z"] = ((feat[c] - mean) / std.clip(lower=0.5)).fillna(0).clip(-10, 50)
        peer = feat.groupby(["role", "day"])[c]
        feat[f"{c}_peer_z"] = ((feat[c] - peer.transform("mean")) / peer.transform("std").clip(lower=0.5)).fillna(0).clip(-10, 50)
    return feat


def model_columns(feat: pd.DataFrame) -> list[str]:
    return BASE_FEATURES + [c for c in feat.columns if c.endswith("_z")]


def explain_row(row: pd.Series, top_n: int = 3) -> list[str]:
    """Plain-language reasons: the largest personal deviations."""
    zs = {c: row.get(f"{c}_z", 0) for c in DEVIATION_SOURCES if c != "first_logon_hour"}
    out = []
    for c, z in sorted(zs.items(), key=lambda t: -t[1])[:top_n]:
        if z >= 2:
            out.append(f"{READABLE[c]}: {row[c]:g} today ({z:.1f}σ above personal baseline)")
    return out
