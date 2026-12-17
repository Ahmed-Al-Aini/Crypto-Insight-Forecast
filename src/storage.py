import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "crypto_market.db"

def get_connection(db_path=DB_PATH):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS market_ohlcv (
            symbol TEXT NOT NULL,
            interval TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL NOT NULL,
            volume REAL,
            source TEXT DEFAULT 'Yahoo Finance',
            saved_at TEXT DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (symbol, interval, timestamp)
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_market_symbol_time
        ON market_ohlcv(symbol, interval, timestamp)
    """)
    conn.commit()
    return conn

def upsert_market_data(df, symbol, interval, db_path=DB_PATH, source="Yahoo Finance"):
    if df.empty:
        return 0
    rows = []
    for r in df.itertuples(index=False):
        rows.append((
            symbol, interval, pd.Timestamp(r.Date).isoformat(),
            float(r.Open), float(r.High), float(r.Low),
            float(r.Close), float(r.Volume), source
        ))
    conn = get_connection(db_path)
    before = conn.total_changes
    conn.executemany("""
        INSERT INTO market_ohlcv
        (symbol, interval, timestamp, open, high, low, close, volume, source)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol, interval, timestamp) DO UPDATE SET
            open=excluded.open, high=excluded.high, low=excluded.low,
            close=excluded.close, volume=excluded.volume,
            source=excluded.source, saved_at=CURRENT_TIMESTAMP
    """, rows)
    changed = conn.total_changes - before
    conn.commit()
    conn.close()
    return changed

def read_market_data(symbol, interval="1d", db_path=DB_PATH, limit=None):
    conn = get_connection(db_path)
    sql = """
        SELECT timestamp AS Date, open AS Open, high AS High, low AS Low,
               close AS Close, volume AS Volume
        FROM market_ohlcv
        WHERE symbol=? AND interval=?
        ORDER BY timestamp
    """
    params = [symbol, interval]
    if limit:
        sql = """
            SELECT * FROM (
                SELECT timestamp AS Date, open AS Open, high AS High, low AS Low,
                       close AS Close, volume AS Volume
                FROM market_ohlcv WHERE symbol=? AND interval=?
                ORDER BY timestamp DESC LIMIT ?
            ) ORDER BY Date
        """
        params.append(int(limit))
    df = pd.read_sql_query(sql, conn, params=params)
    conn.close()
    if not df.empty:
        df["Date"] = pd.to_datetime(df["Date"], utc=True, errors="coerce")
    return df

def get_storage_stats(db_path=DB_PATH):
    conn = get_connection(db_path)
    stats = pd.read_sql_query("""
        SELECT symbol AS العملة, interval AS الفاصل,
               COUNT(*) AS عدد_السجلات,
               MIN(timestamp) AS من_تاريخ,
               MAX(timestamp) AS إلى_تاريخ
        FROM market_ohlcv
        GROUP BY symbol, interval
        ORDER BY symbol, interval
    """, conn)
    conn.close()
    return stats

def get_last_timestamp(symbol, interval="1d", db_path=DB_PATH):
    df = read_market_data(symbol, interval, db_path, limit=1)
    if df.empty:
        return None
    return df["Date"].iloc[-1]


# أضف هذه الدالة في نهاية storage.py
def get_data_span(symbol, interval="1d", db_path=DB_PATH):
    """يعيد ملخص نطاق البيانات المحفوظة (بلا حذف — إضافة فقط)."""
    df = read_market_data(symbol, interval, db_path)
    if df.empty:
        return None
    start = df["Date"].min()
    end = df["Date"].max()
    return {
        "rows": len(df),
        "start": start,
        "end": end,
        "years": (end - start).days / 365.25,
        "interval": interval,
    }