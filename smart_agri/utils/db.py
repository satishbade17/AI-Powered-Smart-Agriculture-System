"""SQLite history of predictions (so the dashboard/report has data)."""
import sqlite3
import json
from pathlib import Path
import pandas as pd

DB = Path(__file__).resolve().parent.parent / "data" / "history.db"


def _conn():
    c = sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS history(
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT DEFAULT CURRENT_TIMESTAMP,
        kind TEXT, inputs TEXT, result TEXT)""")
    return c


def log(kind: str, inputs: dict, result: str):
    with _conn() as c:
        c.execute("INSERT INTO history(kind,inputs,result) VALUES(?,?,?)",
                  (kind, json.dumps(inputs, default=str), result))


def read_history(limit: int = 200) -> pd.DataFrame:
    with _conn() as c:
        return pd.read_sql("SELECT ts,kind,inputs,result FROM history ORDER BY id DESC LIMIT ?",
                           c, params=(limit,))
