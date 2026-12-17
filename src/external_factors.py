"""جلب العوامل الخارجية المجانية التي تؤثر على أسعار الكريبتو."""
from __future__ import annotations
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timezone


def fetch_fear_greed(days: int = 2000) -> pd.DataFrame:
    """
    مؤشر الخوف والطمع (0-100).
    0 = خوف شديد (فرصة شراء تاريخياً)
    100 = طمع شديد (احتمال تصحيح)
    """
    try:
        url = f"https://api.alternative.me/fng/?limit={days}"
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        data = r.json().get("data", [])
        if not data:
            return pd.DataFrame()
        df = pd.DataFrame(data)
        df["Date"] = pd.to_datetime(
            df["timestamp"].astype(int), unit="s", utc=True)
        df["fear_greed"] = pd.to_numeric(df["value"], errors="coerce")
        return df[["Date", "fear_greed"]].sort_values("Date").reset_index(drop=True)
    except Exception as e:
        print(f"Fear&Greed failed: {e}")
        return pd.DataFrame()


def fetch_macro_yahoo(start: str = "2015-01-01") -> pd.DataFrame:
    """
    جلب VIX + DXY + S&P 500 + Gold من Yahoo.
    هذه الأربعة تحرك الكريبتو بشكل مباشر.
    """
    import yfinance as yf
    symbols = {
        "^VIX": "vix",           # مؤشر الخوف في الأسهم
        "DX-Y.NYB": "dxy",       # مؤشر الدولار (ارتباط سالب)
        "^GSPC": "sp500",        # ستاندرد آند بورز
        "GC=F": "gold",          # الذهب (ملاذ آمن بديل)
    }
    frames = {}
    for ticker, name in symbols.items():
        try:
            df = yf.download(ticker, start=start, progress=False,
                             auto_adjust=False, threads=False, timeout=20)
            if df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.reset_index()[["Date", "Close"]].rename(
                columns={"Close": name})
            df["Date"] = pd.to_datetime(df["Date"], utc=True)
            frames[name] = df
        except Exception as e:
            print(f"{ticker} failed: {e}")

    if not frames:
        return pd.DataFrame()

    merged = None
    for name, df in frames.items():
        merged = df if merged is None else merged.merge(
            df, on="Date", how="outer")
    return merged.sort_values("Date").reset_index(drop=True)


def fetch_btc_dominance() -> pd.DataFrame:
    """
    نسبة هيمنة BTC على السوق الكلي.
    ارتفاع الهيمنة = أموال تخرج من Altcoins إلى BTC (إشارة خوف).
    """
    try:
        url = "https://api.coingecko.com/api/v3/global"
        r = requests.get(url, timeout=20,
                        headers={"accept": "application/json"})
        r.raise_for_status()
        data = r.json().get("data", {})
        dominance = data.get("market_cap_percentage", {}).get("btc")
        if dominance is None:
            return pd.DataFrame()
        return pd.DataFrame([{
            "Date": pd.Timestamp.now(tz="UTC").normalize(),
            "btc_dominance": float(dominance),
        }])
    except Exception as e:
        print(f"BTC dominance failed: {e}")
        return pd.DataFrame()


def fetch_funding_rates(symbol: str = "BTCUSDT",
                        limit: int = 1000) -> pd.DataFrame:
    """
    معدلات التمويل من Binance Futures.
    إيجابي عالٍ = مفرط في الشراء (احتمال تصحيح).
    سلبي = مفرط في البيع (احتمال ارتداد).
    """
    try:
        url = "https://fapi.binance.com/fapi/v1/fundingRate"
        params = {"symbol": symbol, "limit": limit}
        r = requests.get(url, params=params, timeout=20)
        r.raise_for_status()
        data = r.json()
        if not data:
            return pd.DataFrame()
        df = pd.DataFrame(data)
        df["Date"] = pd.to_datetime(
            df["fundingTime"].astype(int), unit="ms", utc=True)
        df["funding_rate"] = pd.to_numeric(
            df["fundingRate"], errors="coerce")
        df = df.groupby(df["Date"].dt.date).agg(
            funding_rate=("funding_rate", "mean")).reset_index()
        df["Date"] = pd.to_datetime(df["Date"], utc=True)
        return df.sort_values("Date").reset_index(drop=True)
    except Exception as e:
        print(f"Funding rates failed: {e}")
        return pd.DataFrame()


def fetch_all_external(start: str = "2015-01-01") -> dict:
    """
    يجلب كل المصادر مرة واحدة.
    يعيد dict من DataFrames لدمجها لاحقاً.
    """
    return {
        "fear_greed": fetch_fear_greed(),
        "macro": fetch_macro_yahoo(start=start),
        "btc_dominance": fetch_btc_dominance(),
        "funding": fetch_funding_rates(),
    }


def merge_external_into_market(market_df: pd.DataFrame,
                                external: dict) -> pd.DataFrame:
    """
    دمج العوامل الخارجية في جدول السوق.
    - Fear&Greed: forward-fill (يومي)
    - Macro: forward-fill (يومي)
    - Dominance: قيمة واحدة حالية (للأيام السابقة: NaN → ffill)
    - Funding: forward-fill
    """
    if market_df.empty:
        return market_df

    df = market_df.copy()
    df["Date"] = pd.to_datetime(df["Date"], utc=True)
    df = df.sort_values("Date").reset_index(drop=True)
    df["_date_only"] = df["Date"].dt.tz_convert("UTC").dt.normalize()

    # Fear & Greed
    fg = external.get("fear_greed")
    if fg is not None and not fg.empty:
        fg = fg.copy()
        fg["_date_only"] = pd.to_datetime(fg["Date"], utc=True).dt.normalize()
        fg = fg[["_date_only", "fear_greed"]].drop_duplicates("_date_only")
        df = df.merge(fg, on="_date_only", how="left")
        df["fear_greed"] = df["fear_greed"].ffill()

    # Macro (VIX, DXY, SP500, Gold)
    macro = external.get("macro")
    if macro is not None and not macro.empty:
        macro = macro.copy()
        macro["_date_only"] = pd.to_datetime(
            macro["Date"], utc=True).dt.normalize()
        macro = macro.drop_duplicates("_date_only")
        df = df.merge(macro.drop(columns=["Date"]), on="_date_only", how="left")
        for col in ["vix", "dxy", "sp500", "gold"]:
            if col in df.columns:
                df[col] = df[col].ffill()

    # BTC dominance
    dom = external.get("btc_dominance")
    if dom is not None and not dom.empty:
        df["btc_dominance"] = float(dom["btc_dominance"].iloc[-1])

    # Funding rates
    fr = external.get("funding")
    if fr is not None and not fr.empty:
        fr = fr.copy()
        fr["_date_only"] = pd.to_datetime(fr["Date"], utc=True).dt.normalize()
        fr = fr[["_date_only", "funding_rate"]].drop_duplicates("_date_only")
        df = df.merge(fr, on="_date_only", how="left")
        df["funding_rate"] = df["funding_rate"].fillna(0).ffill()

    df = df.drop(columns=["_date_only"])
    return df.sort_values("Date").reset_index(drop=True)