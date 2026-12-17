import numpy as np
import pandas as pd

FEATURE_COLUMNS = None

# ═══════════════════════════════════════════════════════════
# أعمدة لا يجب أن تكون خصائص
# ═══════════════════════════════════════════════════════════
RAW_PRICE_COLS = ["Open", "High", "Low", "Close", "Volume", "Adj Close"]
NON_FEATURE_COLS = (
    {"Date", "target", "target_return", "target_price"}
    | set(RAW_PRICE_COLS)
)


def rsi(series, window=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out = out.mask((loss == 0) & (gain > 0), 100)
    out = out.mask((loss == 0) & (gain == 0), 50)
    return out


def engineer_features(df):
    d = df.copy()
    close = d["Close"]
    high, low, volume = d["High"], d["Low"], d["Volume"]

    # 1) عوائد
    d["return_1"] = close.pct_change()
    for lag in [2, 3, 7, 14]:
        d[f"return_{lag}"] = close.pct_change(lag)

    # 2) متوسطات متحركة
    for w in [5, 10, 20, 50]:
        d[f"sma_{w}"] = close.rolling(w).mean()
        d[f"ema_{w}"] = close.ewm(span=w, adjust=False).mean()
        d[f"volatility_{w}"] = d["return_1"].rolling(w).std()

    # 3) RSI / MACD
    d["rsi_14"] = rsi(close)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    d["macd"] = ema12 - ema26
    d["macd_signal"] = d["macd"].ewm(span=9, adjust=False).mean()

    # 4) نطاق يومي
    d["high_low_range"] = (high - low) / close
    d["open_close_return"] = (d["Close"] - d["Open"]) / d["Open"].replace(0, np.nan)

    # 5) حجم
    d["volume_change"] = d["Volume"].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0)
    d["volume_ma_7"] = d["Volume"].rolling(7).mean()

    # 6) lags
    for lag in [1, 2, 3, 7]:
        d[f"close_lag_{lag}"] = close.shift(lag)
        d[f"volume_lag_{lag}"] = d["Volume"].shift(lag)

    # 7) VWAP / Order Flow
    d["vwap_deviation"] = (close - (high + low + close) / 3) / close
    d["volume_price_trend"] = ((close - close.shift(1)) / close.shift(1)) * volume
    d["volume_ratio"] = volume / volume.rolling(20).mean()

    # 8) الموسمية
    if "Date" in d.columns:
        dates = pd.to_datetime(d["Date"])
        d["day_of_week"] = dates.dt.dayofweek / 6.0
        d["day_of_month"] = dates.dt.day / 31.0
        d["month"] = dates.dt.month / 12.0
        d["month_sin"] = np.sin(2 * np.pi * dates.dt.month / 12)
        d["month_cos"] = np.cos(2 * np.pi * dates.dt.month / 12)

    # 9) Mean Reversion
    d["price_vs_sma20"] = close / close.rolling(20).mean() - 1
    d["price_vs_sma50"] = close / close.rolling(50).mean() - 1
    d["z_score_50"] = (close - close.rolling(50).mean()) / close.rolling(50).std()

    # 10) ATR
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    d["atr_14"] = tr.rolling(14).mean()
    d["atr_ratio"] = tr / d["atr_14"]

    # 11) Money Flow
    typical_price = (high + low + close) / 3
    d["money_flow"] = typical_price * volume
    d["mf_ratio"] = d["money_flow"] / d["money_flow"].rolling(20).mean()

    # 12) عوامل خارجية (إن كانت مدموجة)
    if "fear_greed" in d.columns:
        d["fear_greed_norm"] = d["fear_greed"] / 100.0
        d["fear_greed_ma7"] = d["fear_greed"].rolling(7).mean() / 100.0
        d["fear_extreme"] = (d["fear_greed"] < 20).astype(int)
        d["greed_extreme"] = (d["fear_greed"] > 80).astype(int)
    if "vix" in d.columns:
        d["vix_change"] = d["vix"].pct_change()
        d["vix_high"] = (d["vix"] > 25).astype(int)
        d["vix_ma7"] = d["vix"].rolling(7).mean()
    if "dxy" in d.columns:
        d["dxy_change"] = d["dxy"].pct_change()
        d["dxy_ma20"] = d["dxy"].rolling(20).mean()
    if "sp500" in d.columns:
        d["sp500_return"] = d["sp500"].pct_change()
        d["btc_sp500_corr_30"] = d["return_1"].rolling(30).corr(d["sp500_return"])
    if "gold" in d.columns:
        d["gold_return"] = d["gold"].pct_change()
    if "btc_dominance" in d.columns:
        d["dominance_change"] = d["btc_dominance"].pct_change()
    if "funding_rate" in d.columns:
        d["funding_ma7"] = d["funding_rate"].rolling(7).mean()
        d["funding_extreme_high"] = (d["funding_rate"] > 0.01).astype(int)
        d["funding_extreme_low"] = (d["funding_rate"] < -0.01).astype(int)

    return d.replace([np.inf, -np.inf], np.nan)


def make_supervised_dataset(df, horizon=1):
    if horizon < 1:
        raise ValueError("horizon يجب أن يكون 1 أو أكثر.")
    d = engineer_features(df)
    d["target"] = d["Close"].shift(-horizon)
    feature_cols = [c for c in d.columns if c not in NON_FEATURE_COLS]
    d = d.dropna(subset=feature_cols + ["target"]).reset_index(drop=True)
    if len(d) < 100:
        raise ValueError("عدد الصفوف بعد إنشاء الخصائص غير كافٍ.")
    return d


def make_latest_features(df):
    d = engineer_features(df)
    feature_cols = [c for c in d.columns if c not in NON_FEATURE_COLS]
    row = d.dropna(subset=feature_cols).iloc[[-1]]
    return row[feature_cols].astype(float)


def make_supervised_dataset_returns(df, horizon=1):
    d = engineer_features(df)
    d["target_return"] = d["Close"].shift(-horizon) / d["Close"] - 1
    d["target_price"] = d["Close"].shift(-horizon)
    feature_cols = [c for c in d.columns if c not in NON_FEATURE_COLS]
    d = d.dropna(subset=feature_cols + ["target_return", "target_price"]).reset_index(drop=True)
    if len(d) < 100:
        raise ValueError("بيانات غير كافية.")
    return d