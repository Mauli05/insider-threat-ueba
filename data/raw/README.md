Extract the CERT Insider Threat Test Dataset (e.g. r4.2) into `data/raw/r4.2/` so that `logon.csv`, `device.csv`,
`file.csv`, `email.csv`, `http.csv`, `LDAP/` and `answers/` are inside it. Then run:

    python -m src.train --data data/raw/r4.2 --chunksize 2000000

This folder is git-ignored.
