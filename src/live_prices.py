"""Fetch current cryptocurrency market snapshots from CoinGecko."""
from __future__ import annotations

import requests
import pandas as pd

COIN_IDS = {
    "BTC-USD": "bitcoin",
    "ETH-USD": "ethereum",
    "SOL-USD": "solana",
    "BNB-USD": "binancecoin",
    "XRP-USD": "ripple",
    "ADA-USD": "cardano",
    "DOGE-USD": "dogecoin",
}


def fetch_live_prices(symbols: list[str] | None = None) -> pd.DataFrame:
    """Return the latest aggregated market snapshot for the selected symbols."""
    symbols = symbols or list(COIN_IDS)
    coin_ids = [COIN_IDS[s] for s in symbols if s in COIN_IDS]
    if not coin_ids:
        return pd.DataFrame()

    url = "https://api.coingecko.com/api/v3/coins/markets"
    params = {
        "vs_currency": "usd",
        "ids": ",".join(coin_ids),
        "order": "market_cap_desc",
        "per_page": len(coin_ids),
        "page": 1,
        "sparkline": "false",
        "price_change_percentage": "24h",
    }
    response = requests.get(url, params=params, timeout=20,
                            headers={"accept": "application/json", "user-agent": "CryptoInsightGraduationProject/1.0"})
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise ValueError("استجابة مزود الأسعار غير متوقعة")

    rows = []
    reverse = {v: k for k, v in COIN_IDS.items()}
    for coin in payload:
        rows.append({
            "الرمز": reverse.get(coin.get("id"), coin.get("symbol", "").upper()),
            "العملة": coin.get("name"),
            "السعر (USD)": coin.get("current_price"),
            "التغير 24 ساعة (%)": coin.get("price_change_percentage_24h"),
            "أعلى سعر 24 ساعة": coin.get("high_24h"),
            "أدنى سعر 24 ساعة": coin.get("low_24h"),
            "حجم التداول 24 ساعة": coin.get("total_volume"),
            "القيمة السوقية": coin.get("market_cap"),
            "آخر تحديث للمصدر": coin.get("last_updated"),
        })
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["الرمز"] = pd.Categorical(frame["الرمز"], categories=symbols, ordered=True)
        frame = frame.sort_values("الرمز").reset_index(drop=True)
    return frame
