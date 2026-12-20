import streamlit as st
from ui.common import page_header, run_action, function_status

def render():
    page_header("تحليل السوق", "ملخص السوق والاتجاه والعوائد والتذبذب.")
    symbol = st.text_input("رمز العملة", "BTC/USDT", key="market_analysis_symbol")
    for name, label in [
        ("get_market_summary", "إنشاء ملخص السوق"),
        ("analyze_market_trend", "تحليل اتجاه السوق"),
        ("calculate_volatility", "حساب التقلب"),
        ("calculate_returns", "حساب العوائد"),
    ]:
        function_status(name)
        if st.button(label, key=f"btn_{name}", use_container_width=True):
            run_action(name, symbol=symbol)
