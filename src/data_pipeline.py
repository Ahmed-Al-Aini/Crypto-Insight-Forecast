import pandas as pd
import numpy as np

REQUIRED = ["Date", "Close"]

def fetch_market_data(symbol="BTC-USD", period="5y", interval="1d"):
    import yfinance as yf
    # Yahoo يسمح للساعة بـ 730 يوماً (2y) فقط، وللدقيقة بـ 7 أيام
    INTRADAY_MAX_PERIODS = {
        "1m" : {"1d", "5d"},
        "5m" : {"1d", "5d", "1mo"},
        "15m" : {"1d", "5d", "1mo"},
        "30m" : {"1d", "5d", "1mo"},
        "1h" : {"1d", "5d", "1mo", "3mo", "6mo", "1y", "2y"},
        }
    if interval in INTRADAY_MAX_PERIODS :
        if period not in INTRADAY_MAX_PERIODS[interval] :
            raise ValueError(
                f"Yahoo يقيّد الفاصل {interval} بفترات: "
                f"{', '.join(sorted(INTRADAY_MAX_PERIODS[interval]))}."
                )
    frame = yf.download(
        symbol, period=period, interval=interval,
        auto_adjust=False, progress=False, threads=False,
        multi_level_index=False, timeout=20
    )
    if frame is None or frame.empty:
        raise ValueError("تعذر جلب البيانات. تحقق من الرمز أو الفترة أو الاتصال.")
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    return frame.reset_index()

def load_csv(file_obj):
    return pd.read_csv(file_obj)

def clean_market_data(raw, return_report=False):
    """
    تنظيف متحفظ يحافظ على الإشارة السعرية:
      - لا يحذف القيم الشاذة السعرية (قد تكون تحركات حقيقية).
      - يزيل فقط الصفوف غير الصالحة أو المتعارضة OHLC.
      - يملأ فقط Open/High/Low الناقصة من Close (وليس Close نفسه).
      - يوحّد المنطقة الزمنية UTC ويرتّب زمنياً.
    """
    report = {"steps": [], "warnings": []}
    df = raw.copy()
    report["original_rows"] = len(df)

    # 1) توحيد أسماء الأعمدة
    aliases = {
        "date":"Date", "datetime":"Date", "timestamp":"Date",
        "open":"Open", "high":"High", "low":"Low",
        "close":"Close", "adj close":"Adj Close", "adj_close":"Adj Close",
        "volume":"Volume",
    }
    mapping = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in aliases:
            mapping[col] = aliases[key]
    df = df.rename(columns=mapping)

    if "Date" not in df.columns:
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index().rename(columns={"index":"Date"})
        else:
            raise ValueError("لم يتم العثور على عمود Date/Datetime.")
    if "Close" not in df.columns:
        raise ValueError("عمود Close مطلوب.")

    # 2) توحيد الأنواع والتوقيت
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True)
    numeric = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    for col in numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3) إسقاط الصفوف غير الصالحة (تاريخ أو إغلاق مفقود)
    n = len(df)
    df = df.dropna(subset=["Date", "Close"])
    report["steps"].append(("dropped_missing_date_or_close", n - len(df)))

    # 4) توحيد المنطقة الزمنية + الترتيب
    df = df.sort_values("Date")

    # 5) إزالة التكرار (آخر قيمة تفوز)
    n = len(df)
    df = df.drop_duplicates(subset=["Date"], keep="last")
    report["steps"].append(("dropped_duplicate_dates", n - len(df)))

    # 6) إسقاط الإغلاق غير الموجب
    n = len(df)
    df = df[df["Close"] > 0]
    report["steps"].append(("dropped_nonpositive_close", n - len(df)))

    # 7) تعبئة OHLC الناقصة من Close (لا نلمس Close نفسه)
    for col in ["Open", "High", "Low"]:
        if col not in df.columns:
            df[col] = df["Close"]
        else:
            df[col] = df[col].fillna(df["Close"])

    # 8) إسقاط الصفوف المتعارضة OHLC:
    #    High يجب أن يكون ≥ max(Open, Close)، Low يجب أن يكون ≤ min(Open, Close)
    n = len(df)
    if not df.empty:
        hh = df[["Open", "Close"]].max(axis=1)
        ll = df[["Open", "Close"]].min(axis=1)
        # نسمح بهامش صغير جداً (±0.5%) لتفادي رفض قيم مقرّبة
        ok = (df["High"] >= hh * 0.995) & (df["Low"] <= ll * 1.005)
        df = df[ok]
    report["steps"].append(("dropped_inconsistent_ohlc", n - len(df)))

    # 9) المجلد (Volume): تعبئة صفرية وقصّ عند الصفر
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    else:
        df["Volume"] = df["Volume"].fillna(0).clip(lower=0)

    # 10) إزالة inf/NaN متبقية في Close
    n = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Close"])
    report["steps"].append(("dropped_inf_nan_close", n - len(df)))

    # 11) تحقق من الفجوات الزمنية (معلومة فقط — لا نحذف)
    if len(df) >= 2:
        gaps = df["Date"].diff().dt.total_seconds()
        # نقدّر الفاصل السائد بـ median
        expected = gaps.median()
        if expected and expected > 0:
            big = (gaps > expected * 3).sum()
            if big > 0:
                report["warnings"].append(
                    f"عدد {int(big)} فجوة زمنية كبيرة (> 3× الفاصل السائد).")
        # أسعار راكدة: نفس Close تكرر 5+ مرات متتالية
        same_close = (df["Close"].diff() == 0).astype(int)
        run_len = same_close.groupby((same_close != same_close.shift()).cumsum()).cumsum()
        if (run_len >= 5).any():
            n_stale = int((run_len >= 5).sum())
            report["warnings"].append(
                f"عدد {n_stale} صف بسعر إغلاق راكد متكرر (قد يشير لجودة بيانات ضعيفة).")

    # 12) توحيد الأعمدة النهائية
    df = df[["Date", "Open", "High", "Low", "Close", "Volume"]].reset_index(drop=True)
    report["final_rows"] = len(df)
    report["total_dropped"] = report["original_rows"] - report["final_rows"]
    report["drop_pct"] = 100 * report["total_dropped"] / max(report["original_rows"], 1)

    if len(df) < 100:
        raise ValueError(f"البيانات المتاحة قليلة ({len(df)} صفاً). استخدم سجلاً أطول.")

    if return_report:
        return df, report
    return df


# أضف في نهاية data_pipeline.py
def fetch_max_history(symbol, interval="1d"):
    """
    يجلب أطول تاريخ ممكن من Yahoo Finance.
    قيود المصدر:
      - 1d: من 1960s (عملياً كامل عمر العملة)
      - 1h: آخر 730 يوماً فقط
    """
    return fetch_market_data(symbol, period="max", interval=interval)


def enrich_with_history(existing_df, new_df):
    """
    دمج الصفوف الجديدة مع القديمة (بلا فقدان لأي صف تاريخي).
    يُستخدم عند الرغبة بتوسيع السجل نحو الماضي.
    """
    import pandas as pd
    if existing_df is None or existing_df.empty:
        return new_df
    combined = pd.concat([existing_df, new_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["Date"], keep="last")
    return combined.sort_values("Date").reset_index(drop=True)