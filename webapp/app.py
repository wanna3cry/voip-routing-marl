"""
Веб-застосунок магістерської роботи: результати експериментів, демонстрації, СППР, датасет.

Запуск з кореня проєкту: streamlit run webapp/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(page_title="Маршрутизація VoIP-трафіку", page_icon=":material/call:", layout="wide")

from webapp import pages_data, pages_demo, pages_dss, pages_results

# Невеликі правки вигляду: щільніший верх сторінки, акуратні картки метрик
st.markdown("""
<style>
.block-container {padding-top: 3.2rem; padding-bottom: 2rem; max-width: 1400px;}
h2 {font-weight: 650; letter-spacing: -0.01em; margin-bottom: 0.1rem;}
[data-testid="stMetricLabel"] p {font-size: 0.82rem; color: #5b6576;}
[data-testid="stMetricDelta"] {font-size: 0.8rem;}
[data-testid="stCaptionContainer"] {color: #6b7484;}
</style>
""", unsafe_allow_html=True)

PAGES = {
    "Результати": [
        st.Page(pages_results.page_multi, title="30 напрямків", default=True),
        st.Page(pages_results.page_single, title="1 напрямок", url_path="single"),
        st.Page(pages_results.page_scenarios, title="Сценарії", url_path="scenarios"),
        st.Page(pages_results.page_walk_forward, title="Walk-forward", url_path="walk-forward"),
        st.Page(pages_results.page_sensitivity, title="Чутливість", url_path="sensitivity"),
        st.Page(pages_results.page_pareto, title="Маржа проти якості", url_path="pareto"),
    ],
    "Демонстрації": [
        st.Page(pages_demo.page_live_training, title="Навчання наживо", url_path="live"),
        st.Page(pages_demo.page_step_by_step, title="Покрокове порівняння", url_path="step"),
        st.Page(pages_demo.page_market, title="Генератор ринку", url_path="market"),
    ],
    "СППР": [
        st.Page(pages_dss.page_monitoring, title="Моніторинг", url_path="monitoring"),
        st.Page(pages_dss.page_economics, title="Економічний ефект", url_path="economics"),
        st.Page(pages_dss.page_llm, title="Пояснення рішень", url_path="explain"),
        st.Page(pages_dss.page_performance, title="Продуктивність", url_path="performance"),
    ],
    "Дані": [
        st.Page(pages_data.page_dataset, title="Датасет", url_path="dataset"),
    ],
}

st.navigation(PAGES, position="top").run()
