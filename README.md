# ML Project 4 — Insider Threat & Anomalous User Behaviour Detection (UEBA)

Learns every employee's normal digital behaviour from logon, USB, file, email and web logs, and raises a **risk score**
when someone suddenly behaves differently — the approach behind UEBA modules in modern SIEMs. Because labelled insiders
are rare, detection is **unsupervised** (Isolation Forest + Local Outlier Factor + autoencoder) and evaluated as a
**ranking problem**: how many real insiders appear in the analysts' daily top-K list, and how fast.

```mermaid
flowchart LR
    L[logon / device / file / email / http logs] --> F[user-day features]
    F --> B[personal 30-day baseline z-scores + peer-group z-scores]
    B --> M[IForest + LOF + autoencoder fitted on baseline weeks]
    M --> R[decayed risk score + rule boosts]
    R --> D[analyst dashboard + feedback]
```

## Project structure

```
ml4_insider_threat_ueba/
├── data/sample/                 # CERT r4.2-format logs: logon, device, file, email, http, LDAP/, answers/
├── notebooks/01_end_to_end_ueba.ipynb
├── src/
│   ├── data.py                  # CERT loaders (chunked reading for the 14 GB http.csv), LDAP, answers
│   ├── features.py              # 20 user-day features + personal & peer z-scores + plain-language reasons
│   ├── models.py                # anomaly ensemble (percentile-calibrated), risk aggregation, rule boosts
│   ├── evaluate.py              # precision@K, recall@K, user-day AUC, time-to-detect
│   ├── train.py                 # end-to-end pipeline
│   └── predict.py               # score new logs, top-K users, analyst feedback store
├── app/streamlit_app.py         # daily top-K list, user timeline, reasons, verdict form
├── api/main.py                  # /risk/top, /risk/user/{id}, /feedback
├── scripts/make_sample_data.py  # synthetic generator with 3 CERT-style insider scenarios
└── tests/test_pipeline.py
```

## Quick start

```bash
cd ml4_insider_threat_ueba
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train            # ~5 s -> reports/user_day_scores.csv, reports/metrics.json
python -m src.predict --top 10
streamlit run app/streamlit_app.py
uvicorn api.main:app --port 8000
pytest -q
```

## Data

**Bundled sample** — 60 users, ~150 days, synthetic logs in the exact CERT r4.2 column layout, with six insiders across
three scenarios modelled on the CERT storylines:
1. after-hours logons + first-ever USB use + uploads to wikileaks.org, then the user leaves;
2. job-site browsing / CV to a competitor, then heavy USB data theft;
3. disgruntled admin: keylogger download, logon to the supervisor's PC, alarming mass email.

**Real dataset** — CMU SEI *Insider Threat Test Dataset* (r4.2 recommended), available from CMU's KiltHub repository.
Extract it to `data/raw/r4.2/` and run:

```bash
python -m src.train --data data/raw/r4.2 --chunksize 2000000
```

The loaders read only the needed columns in chunks. For full-scale work convert the CSVs to Parquet and aggregate
with DuckDB or Polars. The same feature code works on your own Windows event logs (4624/4625/4663), Entra ID sign-ins,
VPN and proxy logs once mapped to the same columns.

## Results on the bundled sample

| Metric | Value |
|---|---|
| Insiders in the top-5 riskiest users (precision@5 / recall@5) | 1.00 / 0.83 |
| Recall@10 | 1.00 |
| User-day ROC-AUC | 0.98 |
| Days to appear in the daily top-5 after malicious activity starts | 0–4 |

Synthetic insiders are cleaner than real ones — expect lower numbers on CERT r4.2. Report precision@K with K equal to
your analysts' real daily capacity.

## How it works

1. **User-day features** — logons (after-hours, other people's PCs, first logon hour), USB connects, files copied to
   removable media (.exe/.zip), email (external, personal webmail, attachments, max recipients), web (job sites, cloud
   storage, leak/hacking sites).
2. **Baselines** — z-score versus the user's own previous 30 active days (std floored so a first-ever event gives a large
   but finite score) and versus users with the same role on the same day.
3. **Detectors** fitted on the first 6 weeks (assumed mostly normal): Isolation Forest, LOF (novelty mode) and an MLP
   autoencoder; each score is converted to a percentile of the baseline distribution and averaged.
4. **Risk** — exponentially decayed accumulation of days above the 95th percentile (half-life 3 days) plus rule
   boosts (first USB + mass copy, leak sites, mass email, USB on someone else's PC).
5. **Explanations** — the largest personal deviations in plain language, e.g. “files copied to removable media: 22
   today (21.5σ above personal baseline)”.
6. **Feedback** — analyst verdicts are stored as labels for a later supervised re-ranker (semi-supervised loop).

## Privacy & governance

Pseudonymise user IDs, restrict dashboard access, keep an audit trail, and follow HR/legal policy and data-protection
law (India's DPDP Act 2023, GDPR where applicable). Monitor behaviour, not people; never act on a score alone.

## Resume bullet

> Built an unsupervised UEBA engine (Isolation Forest + LOF + autoencoder) over [N]M CERT insider-threat log events
> with personal and peer baselines, ranking [X] of [Y] insiders in the analysts' top-[K] list within [D] days, plus an
> explainable Streamlit dashboard with an analyst feedback loop.
