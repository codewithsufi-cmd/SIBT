"""Copy every table from the local SQLite file into Supabase Postgres (safe to re-run)."""
import os
import sqlite3

import pandas as pd
from sqlalchemy import create_engine, text

SQLITE_PATH = "data/landchange.db"

url = os.environ.get("DATABASE_URL")
if not url:
    raise SystemExit("Set DATABASE_URL first.")
if url.startswith("postgres://"):
    url = url.replace("postgres://", "postgresql://", 1)

pg = create_engine(url, pool_pre_ping=True)
src = sqlite3.connect(SQLITE_PATH)

tables = [r[0] for r in src.execute(
    "SELECT name FROM sqlite_master WHERE type='table' "
    "AND name NOT LIKE 'sqlite_%' ORDER BY name")]
print("SQLite tables:", tables)

all_ok = True
for t in tables:
    df = pd.read_sql_query(f'SELECT * FROM "{t}"', src)
    df.to_sql(t, pg, if_exists="replace", index=False,
              method="multi", chunksize=500)
    with pg.connect() as conn:
        n = conn.execute(text(f'SELECT COUNT(*) FROM "{t}"')).scalar()
    ok = (n == len(df))
    all_ok = all_ok and ok
    print(f"{t}: sqlite={len(df)} postgres={n} {'OK' if ok else 'MISMATCH'}")

print("All tables match." if all_ok else "WARNING: some tables do not match.")