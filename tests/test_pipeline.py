from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src import config
from src.features import add_deviations, build_user_day, explain_row

ROOT = Path(__file__).resolve().parents[1]


def _tiny_logs():
    ts = pd.to_datetime(["2010-01-04 08:00", "2010-01-04 17:00", "2010-01-05 23:30", "2010-01-05 23:59"])
    logon = pd.DataFrame({"date": ts, "user": ["U1"] * 4, "pc": ["PC1", "PC1", "PC2", "PC2"],
                          "activity": ["Logon", "Logoff", "Logon", "Logoff"]})
    device = pd.DataFrame({"date": ts[2:3], "user": ["U1"], "pc": ["PC2"], "activity": ["Connect"]})
    file = pd.DataFrame({"date": ts[2:3], "user": ["U1"], "pc": ["PC2"], "filename": ["R:\\x.zip"]})
    email = pd.DataFrame({"date": ts[:1], "user": ["U1"], "pc": ["PC1"], "to": ["a@gmail.com;b@dtaa.com"],
                          "cc": [""], "bcc": [""], "size": [2048], "attachments": [1]})
    http = pd.DataFrame({"date": ts[2:4], "user": ["U1", "U1"], "pc": ["PC2", "PC2"],
                         "url": ["http://wikileaks.org/a", "http://indeed.com/jobs"]})
    return {"logon": logon, "device": device, "file": file, "email": email, "http": http}


def test_user_day_features():
    f = build_user_day(_tiny_logs()).set_index("day")
    d2 = f.loc[pd.Timestamp("2010-01-05")]
    assert d2["n_after_hours_logons"] == 1 and d2["n_usb_after_hours"] == 1
    assert d2["n_exe_zip_files"] == 1 and d2["n_leak_hack"] == 1 and d2["n_job_site"] == 1
    d1 = f.loc[pd.Timestamp("2010-01-04")]
    assert d1["n_personal_recipients"] == 1 and d1["n_external_recipients"] == 1


def test_deviation_and_explanation():
    days = pd.date_range("2010-01-01", periods=12)
    feat = pd.DataFrame({"user": "U1", "day": days, **{c: 0.0 for c in
                         ["n_logons", "n_after_hours_logons", "first_logon_hour", "n_distinct_pcs", "n_other_pcs",
                          "is_weekend", "n_usb", "n_usb_after_hours", "n_files_to_usb", "n_exe_zip_files", "n_emails",
                          "n_external_recipients", "n_personal_recipients", "n_attachments", "max_recipients",
                          "email_kb", "n_http", "n_job_site", "n_cloud_storage", "n_leak_hack"]}})
    feat.loc[11, "n_files_to_usb"] = 30
    out = add_deviations(feat)
    assert out.loc[11, "n_files_to_usb_z"] > 10
    assert "files copied to removable media" in explain_row(out.loc[11])[0]


@pytest.fixture(scope="module")
def metrics(tmp_path_factory):
    from src.train import run
    return run(out_bundle=tmp_path_factory.mktemp("m") / "b.joblib")


def test_detects_insiders(metrics):
    assert metrics["n_insiders"] == 6
    assert metrics["recall@10"] >= 0.8
    assert metrics["user_day_roc_auc"] > 0.85


def test_api_and_app():
    if not config.SCORES_PATH.exists():
        from src.train import run
        run()
    from api.main import app
    c = TestClient(app)
    top = c.get("/risk/top?k=5").json()
    assert len(top) == 5
    assert c.get(f"/risk/user/{top[0]['user']}").status_code == 200
    assert c.get("/risk/user/NOBODY").status_code == 404
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=180)
    at.run()
    assert not at.exception
