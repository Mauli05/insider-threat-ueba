from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_SAMPLE = ROOT / "data" / "sample"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
BUNDLE_PATH = MODELS_DIR / "ueba_bundle.joblib"
SCORES_PATH = REPORTS_DIR / "user_day_scores.csv"
FEEDBACK_PATH = REPORTS_DIR / "analyst_feedback.csv"
RANDOM_STATE = 42

INTERNAL_DOMAIN = "dtaa.com"
WORK_START, WORK_END = 7, 19                 # outside this window (or weekend) = after hours
BASELINE_WEEKS = 6                            # first weeks used to fit models (assumed mostly normal)
ROLLING_DAYS = 30                             # personal baseline window
RISK_HALFLIFE_DAYS = 3                        # exponential decay of daily anomaly scores
TOP_K = (5, 10, 20)                           # analyst capacity scenarios for precision@K

JOB_SITES = ("monster.com", "indeed.com", "careerbuilder.com", "naukri.com", "glassdoor.com", "jobs.")
CLOUD_STORAGE = ("dropbox.com", "drive.google.com", "mega.nz", "wetransfer.com", "box.com")
LEAK_HACK = ("wikileaks.org", "keylogger", "spectorsoft.com", "hackforums.net")
PERSONAL_MAIL = ("gmail.com", "yahoo.com", "hotmail.com", "outlook.com")
