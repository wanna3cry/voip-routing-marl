"""Датасет викликів (CDR): обсяг, агрегати за джерелом маршрутизації, метрики якості carriers і напрямків."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from ops.cdr_metrics import aggregate_cdr_file
from webapp.ui import MAIN, RESULTS, bar_chart, header, label, metric_row, missing, show

PATH = RESULTS / "call_log.csv"


@st.cache_data(show_spinner="Читаю датасет...")
def _summary(mtime: float):
    with open(PATH, encoding="utf-8") as f:
        total = sum(1 for _ in f) - 1
    by_source = aggregate_cdr_file(PATH, "traffic_source_type")
    by_carrier = aggregate_cdr_file(PATH, "carrier_id")
    by_direction = aggregate_cdr_file(PATH, "direction_id")
    outcomes = pd.concat(c["outcome"].value_counts() for c in pd.read_csv(PATH, usecols=["outcome"], chunksize=500_000))
    return total, by_source, by_carrier, by_direction, outcomes.groupby(level=0).sum()


def page_dataset():
    header("Датасет викликів", "журнал викликів у форматі CDR: 50 напрямків, 40 carriers, 5 типів джерел маршрутизації")
    if not PATH.exists():
        missing("experiments/generate_dataset.py")
        return
    total, by_source, by_carrier, by_direction, outcomes = _summary(PATH.stat().st_mtime)
    metric_row([
        ("Рядків", f"{total:,}".replace(",", " "), None),
        ("Розмір", f"{PATH.stat().st_size / 2**20:.0f} MB", None),
        ("ASR", f"{outcomes.get('answered', 0) / total:.1%}", None),
        ("Збої мережі", f"{outcomes.get('network_fail', 0) / total:.1%}", None),
        ("Хвилин розмов", f"{by_source['хвилини'].sum():,.0f}".replace(",", " "), None),
    ])
    tabs = st.tabs(["За джерелом маршрутизації", "Carriers", "Напрямки", "Результати викликів", "Перегляд"])
    with tabs[0]:
        src = by_source.copy()
        src.index = [label(i) for i in src.index]
        src["прибуток, ц/виклик"] = src["прибуток, €"] * 100 / src["спроби"]
        show(bar_chart(src["прибуток, ц/виклик"].rename_axis("джерело").reset_index(), "джерело", "прибуток, ц/виклик",
                       highlight=[label("myopic_oracle")]))
        st.dataframe(src, width="stretch", column_config=_cfg())
    with tabs[1]:
        d = by_carrier.reset_index()
        chart = alt.Chart(d).mark_circle(size=80, color=MAIN, opacity=0.8).encode(
            x=alt.X("NER:Q", scale=alt.Scale(zero=False)), y=alt.Y("PDD, мс:Q", scale=alt.Scale(zero=False)),
            size=alt.Size("спроби:Q", legend=None), tooltip=["carrier_id", "спроби", alt.Tooltip("ASR:Q", format=".3f"),
                                                             alt.Tooltip("NER:Q", format=".3f"), alt.Tooltip("PDD, мс:Q", format=".0f")])
        show(chart.properties(height=300).configure_view(strokeWidth=0))
        st.dataframe(by_carrier.sort_values("спроби", ascending=False), width="stretch", height=360, column_config=_cfg())
    with tabs[2]:
        st.dataframe(by_direction.sort_values("прибуток, €", ascending=False), width="stretch", height=420,
                     column_config=_cfg())
    with tabs[3]:
        o = (outcomes / total).rename("частка").reset_index().rename(columns={"index": "результат", "outcome": "результат"})
        chart = alt.Chart(o).mark_arc(innerRadius=70).encode(
            theta="частка:Q", color=alt.Color("результат:N", title=None,
                                              scale=alt.Scale(domain=["answered", "no_answer", "network_fail"],
                                                              range=["#59a14f", "#bab0ac", "#e15759"])),
            tooltip=["результат", alt.Tooltip("частка:Q", format=".1%")])
        show(chart.properties(height=280).configure_view(strokeWidth=0).configure_legend(orient="right"))
    with tabs[4]:
        st.dataframe(pd.read_csv(PATH, nrows=1000), width="stretch", height=420)


def _cfg() -> dict:
    return {"ASR": st.column_config.NumberColumn(format="percent"), "NER": st.column_config.NumberColumn(format="percent"),
            "ACD, с": st.column_config.NumberColumn(format="%.0f"), "PDD, мс": st.column_config.NumberColumn(format="%.0f"),
            "хвилини": st.column_config.NumberColumn(format="%.0f"), "прибуток, €": st.column_config.NumberColumn(format="%.0f"),
            "прибуток, ц/виклик": st.column_config.NumberColumn(format="%.2f")}
