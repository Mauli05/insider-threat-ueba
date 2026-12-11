"""Generate a small synthetic dataset in the CMU CERT Insider Threat r4.2 *format*.

Files (same column layout as CERT r4.2, simplified content):
    logon.csv   id,date,user,pc,activity                     (Logon / Logoff)
    device.csv  id,date,user,pc,activity                     (Connect / Disconnect)
    file.csv    id,date,user,pc,filename,content
    email.csv   id,date,user,pc,to,cc,bcc,from,size,attachments,content
    http.csv    id,date,user,pc,url,content
    LDAP/2010-01.csv   employee_name,user_id,email,role,business_unit,functional_unit,department,team,supervisor
    answers/insiders.csv   dataset,scenario,details,user,start,end

Three insider scenarios modelled on the CERT r4.2 storylines are injected:
  1. After-hours logons + first-time USB use + uploads to wikileaks.org, then the user leaves.
  2. Job-site browsing / emailing a competitor, then heavy USB data theft before leaving.
  3. Disgruntled admin: keylogger download, logon to the supervisor's PC, mass alarming email.

    python scripts/make_sample_data.py --users 60 --out data/sample
"""
from __future__ import annotations

import argparse
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

R = random.Random(5)
NP = np.random.default_rng(5)
DOMAIN = "dtaa.com"
ROLES = {"Salesman": "Sales", "ITAdmin": "IT", "Engineer": "Engineering", "Accountant": "Finance",
         "Manager": "Management"}
WORK_SITES = ["intranet.dtaa.com/wiki", "intranet.dtaa.com/hr", "jira.dtaa.com", "confluence.dtaa.com",
              "salesforce.com", "office.com", "github.com", "stackoverflow.com", "docs.python.org"]
NEWS_SITES = ["bbc.co.uk", "cnn.com", "nytimes.com", "espn.com", "weather.com", "reddit.com", "youtube.com",
              "facebook.com", "twitter.com", "amazon.com", "linkedin.com"]
JOB_SITES = ["monster.com", "indeed.com", "careerbuilder.com", "naukri.com", "glassdoor.com", "jobs.lockheedmartin.com"]
CLOUD = ["dropbox.com", "drive.google.com", "mega.nz", "wetransfer.com"]
LEAK_HACK = ["wikileaks.org", "keylogger-download.net", "spectorsoft.com", "hackforums.net"]
PERSONAL = ["gmail.com", "yahoo.com", "hotmail.com", "outlook.com"]


class Log:
    def __init__(self):
        self.rows = {k: [] for k in ("logon", "device", "file", "email", "http")}
        self.n = 0

    def add(self, kind, **kw):
        self.n += 1
        self.rows[kind].append({"id": f"{{{kind[0].upper()}{self.n:07d}}}", **kw})


def fmt(t: datetime) -> str:
    return t.strftime("%m/%d/%Y %H:%M:%S")


def make_users(n: int) -> pd.DataFrame:
    roles = list(ROLES)
    rows = []
    for i in range(n):
        role = roles[i % len(roles)] if i >= len(roles) else roles[i]
        uid = f"{''.join(R.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ') for _ in range(3))}{R.randint(1000, 9999)}"
        rows.append({"employee_name": f"Employee {i:03d}", "user_id": uid, "email": f"{uid.lower()}@{DOMAIN}",
                     "role": role, "business_unit": 1, "functional_unit": ROLES[role], "department": ROLES[role],
                     "team": f"Team {i % 6}", "supervisor": ""})
    df = pd.DataFrame(rows)
    mgr = df[df.role == "Manager"]["employee_name"].tolist()
    df["supervisor"] = [R.choice(mgr) if r != "Manager" else "" for r in df.role]
    df["pc"] = [f"PC-{R.randint(1000, 9999)}" for _ in range(n)]
    df["start_hour"] = NP.normal(8.3, 0.6, n).clip(6.5, 10.5)
    df["usb_user"] = NP.random(n) < 0.25
    df["emails_per_day"] = NP.uniform(2, 7, n)
    df["web_per_day"] = NP.uniform(3, 9, n)
    return df


def normal_day(L: Log, u, day: datetime, pcs: list[str], users: pd.DataFrame) -> None:
    weekend = day.weekday() >= 5
    if weekend and R.random() > 0.04:
        return
    start = day + timedelta(hours=float(u.start_hour + NP.normal(0, 0.4)))
    end = start + timedelta(hours=float(NP.normal(8.8, 0.7)))
    pc = u.pc if R.random() > 0.03 else R.choice(pcs)                  # occasionally use a colleague's PC
    L.add("logon", date=fmt(start), user=u.user_id, pc=pc, activity="Logon")
    if R.random() < 0.3:                                                 # lunch re-logon
        mid = start + timedelta(hours=4)
        L.add("logon", date=fmt(mid), user=u.user_id, pc=pc, activity="Logon")
    L.add("logon", date=fmt(end), user=u.user_id, pc=pc, activity="Logoff")
    if u.usb_user and R.random() < 0.35:
        t = start + timedelta(hours=R.uniform(1, 7))
        L.add("device", date=fmt(t), user=u.user_id, pc=pc, activity="Connect")
        for _ in range(NP.poisson(1.5)):
            L.add("file", date=fmt(t + timedelta(minutes=R.randint(1, 20))), user=u.user_id, pc=pc,
                  filename=f"R:\\{R.choice(['report', 'notes', 'slides', 'data'])}_{R.randint(1, 99)}.{R.choice(['doc', 'pdf', 'xls'])}",
                  content="work document")
        L.add("device", date=fmt(t + timedelta(minutes=30)), user=u.user_id, pc=pc, activity="Disconnect")
    colleagues = users.email.sample(3, random_state=R.randint(0, 10**6)).tolist()
    for _ in range(NP.poisson(u.emails_per_day)):
        t = start + timedelta(hours=R.uniform(0.2, 8.5))
        external = R.random() < 0.06
        to = f"contact{R.randint(1, 50)}@{R.choice(['partner.com', 'vendor.net', 'client.org'])}" if external else R.choice(colleagues)
        L.add("email", date=fmt(t), user=u.user_id, pc=pc, to=to, cc="", bcc="", **{"from": u.email},
              size=int(NP.lognormal(10, 0.8)), attachments=int(R.random() < 0.15), content="project update")
    for _ in range(NP.poisson(u.web_per_day)):
        t = start + timedelta(hours=R.uniform(0.2, 8.5))
        site = R.choice(WORK_SITES) if R.random() < 0.65 else R.choice(NEWS_SITES)
        if R.random() < 0.005:
            site = R.choice(JOB_SITES)
        if R.random() < 0.01:
            site = R.choice(CLOUD)
        L.add("http", date=fmt(t), user=u.user_id, pc=pc, url=f"http://{site}/{R.randint(1, 9999)}", content="")


def insider_day(L: Log, u, day: datetime, scenario: int, supervisor_pc: str, users: pd.DataFrame) -> None:
    """Malicious activity added on top of (or instead of) normal behaviour."""
    if scenario == 1:   # after hours + USB + wikileaks
        t = day + timedelta(hours=R.choice([22, 23, 1, 2]) + R.random())
        L.add("logon", date=fmt(t), user=u.user_id, pc=u.pc, activity="Logon")
        L.add("device", date=fmt(t + timedelta(minutes=5)), user=u.user_id, pc=u.pc, activity="Connect")
        for k in range(R.randint(8, 25)):
            L.add("file", date=fmt(t + timedelta(minutes=6 + k)), user=u.user_id, pc=u.pc,
                  filename=f"R:\\confidential_{k}.{R.choice(['doc', 'pdf', 'zip'])}", content="confidential")
        for k in range(R.randint(2, 5)):
            L.add("http", date=fmt(t + timedelta(minutes=30 + k)), user=u.user_id, pc=u.pc,
                  url=f"http://wikileaks.org/upload/{R.randint(1, 999)}", content="upload")
        L.add("device", date=fmt(t + timedelta(minutes=60)), user=u.user_id, pc=u.pc, activity="Disconnect")
        L.add("logon", date=fmt(t + timedelta(minutes=70)), user=u.user_id, pc=u.pc, activity="Logoff")
    elif scenario == 2:  # job hunting then data theft by USB
        t = day + timedelta(hours=float(u.start_hour) + 1)
        for k in range(R.randint(3, 10)):
            L.add("http", date=fmt(t + timedelta(minutes=7 * k)), user=u.user_id, pc=u.pc,
                  url=f"http://{R.choice(JOB_SITES)}/apply/{R.randint(1, 9999)}", content="job application")
        if R.random() < 0.5:
            L.add("email", date=fmt(t + timedelta(hours=2)), user=u.user_id, pc=u.pc,
                  to=f"recruiter@{R.choice(['competitor.com'] + PERSONAL)}", cc="", bcc="", **{"from": u.email},
                  size=int(NP.lognormal(13, 0.5)), attachments=R.randint(1, 4), content="resume attached")
        if R.random() < 0.6:
            L.add("device", date=fmt(t + timedelta(hours=3)), user=u.user_id, pc=u.pc, activity="Connect")
            for k in range(R.randint(15, 60)):
                L.add("file", date=fmt(t + timedelta(hours=3, minutes=k)), user=u.user_id, pc=u.pc,
                      filename=f"R:\\design_{k}.{R.choice(['doc', 'pdf', 'zip', 'exe'])}", content="ip")
            L.add("device", date=fmt(t + timedelta(hours=4)), user=u.user_id, pc=u.pc, activity="Disconnect")
    elif scenario == 3:  # disgruntled admin: keylogger, supervisor's PC, mass email
        t = day + timedelta(hours=float(u.start_hour) + 2)
        L.add("http", date=fmt(t), user=u.user_id, pc=u.pc, url="http://keylogger-download.net/free", content="keylogger")
        L.add("device", date=fmt(t + timedelta(minutes=10)), user=u.user_id, pc=u.pc, activity="Connect")
        L.add("file", date=fmt(t + timedelta(minutes=11)), user=u.user_id, pc=u.pc, filename="R:\\keylogger.exe", content="")
        L.add("logon", date=fmt(t + timedelta(hours=1)), user=u.user_id, pc=supervisor_pc, activity="Logon")
        L.add("device", date=fmt(t + timedelta(hours=1, minutes=2)), user=u.user_id, pc=supervisor_pc, activity="Connect")
        L.add("logon", date=fmt(t + timedelta(hours=1, minutes=20)), user=u.user_id, pc=supervisor_pc, activity="Logoff")
        if R.random() < 0.5:
            L.add("email", date=fmt(t + timedelta(hours=3)), user=u.user_id, pc=supervisor_pc,
                  to=";".join(users.email.sample(40, random_state=1)), cc="", bcc="", **{"from": u.email},
                  size=20000, attachments=0, content="URGENT: the company is in trouble")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=60)
    ap.add_argument("--start", default="2010-01-04")
    ap.add_argument("--days", type=int, default=150)
    ap.add_argument("--out", default="data/sample")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "LDAP").mkdir(parents=True, exist_ok=True)
    (out / "answers").mkdir(parents=True, exist_ok=True)

    users = make_users(args.users)
    pcs = users.pc.tolist()
    start = datetime.fromisoformat(args.start)
    days = [start + timedelta(days=i) for i in range(args.days)]
    # insiders: 2 per scenario, malicious window after a normal baseline period
    cand = users[users.role != "Manager"].sample(6, random_state=3)
    plan = []
    for k, (_, u) in enumerate(cand.iterrows()):
        sc = [1, 1, 2, 2, 3, 3][k]
        if sc == 3:
            u_idx = users.index[users.user_id == u.user_id][0]
            users.loc[u_idx, "role"] = "ITAdmin"
        s = start + timedelta(days=R.randint(70, 120))
        dur = {1: R.randint(3, 6), 2: R.randint(15, 25), 3: R.randint(2, 3)}[sc]
        plan.append((u.user_id, sc, s, s + timedelta(days=dur)))
        if sc == 1:  # scenario-1 users never used USB before
            users.loc[users.user_id == u.user_id, "usb_user"] = False
    L = Log()
    sup_pc = dict(zip(users.employee_name, users.pc))
    for day in days:
        for _, u in users.iterrows():
            left = any(uid == u.user_id and day > e + timedelta(days=1) for uid, _, _, e in plan)
            if left:          # insider has left the organisation
                continue
            normal_day(L, u, day, pcs, users)
            for uid, sc, s, e in plan:
                if uid == u.user_id and s <= day <= e and day.weekday() < 5 and (sc != 2 or R.random() < 0.7):
                    insider_day(L, u, day, sc, sup_pc.get(u.supervisor, R.choice(pcs)), users)
    for kind, rows in L.rows.items():
        df = pd.DataFrame(rows)
        df = df.assign(_t=pd.to_datetime(df["date"], format="%m/%d/%Y %H:%M:%S")).sort_values("_t").drop(columns="_t")
        df.to_csv(out / f"{kind}.csv", index=False)
        print(f"{kind:<7} {len(df):>7} rows")
    users.drop(columns=["pc", "start_hour", "usb_user", "emails_per_day", "web_per_day"]).to_csv(out / "LDAP" / "2010-01.csv", index=False)
    pd.DataFrame([{"dataset": "sample", "scenario": sc, "details": f"scenario {sc}", "user": uid,
                   "start": fmt(s), "end": fmt(e + timedelta(hours=23, minutes=59))} for uid, sc, s, e in plan]
                 ).to_csv(out / "answers" / "insiders.csv", index=False)
    print("insiders:", [(p[0], p[1]) for p in plan])


if __name__ == "__main__":
    main()
