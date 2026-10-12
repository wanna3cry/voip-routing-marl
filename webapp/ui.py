"""Спільні елементи інтерфейсу: назви стратегій, кольори, завантаження результатів, графіки Altair."""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"

MAIN, ACCENT, GREY, GOOD, BAD = "#2f4b7c", "#f28e2b", "#b8c2d3", "#59a14f", "#e15759"

LABELS = {
    "random": "Випадковий вибір",
    "baseline_lcr": "LCR",
    "lcr_asr_floor": "LCR з порогом ASR 55%",
    "lcr_asr_floor_chain": "LCR з порогом + ланцюжок",
    "qbr": "QBR",
    "q_learning": "Q-learning",
    "contextual_bandit": "Контекстний бандит",
    "dqn": "DQN",
    "dqn_equivariant": "DQN (еквіваріантна мережа)",
    "idqn": "IDQN (мультиагентний DQN)",
    "independent_bandits": "Незалежні бандити",
    "myopic_oracle": "Oracle",
    "ippo_stochastic": "IPPO",
    "ippo_greedy": "IPPO (детермінований)",
    "ippo": "IPPO",
    "ippo_chain": "IPPO + ланцюжок резервів",
    "ippo_chain_arbiter": "IPPO + координатор пулу",
    "ippo_online": "IPPO + дообучення",
    "ippo_constrained": "IPPO + договірні обмеження",
}


def label(name: str) -> str:
    return LABELS.get(name, name)


@st.cache_data(show_spinner=False)
def read_json(name: str, mtime: float = 0.0):
    """Читає results/<name>; mtime у ключі кешу — оновлення файлу скидає кеш."""
    path = RESULTS / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load(name: str):
    path = RESULTS / name
    return read_json(name, path.stat().st_mtime if path.exists() else 0.0)


def missing(script: str):
    st.info(f"Немає результатів. Запустіть `python {script}` з кореня проєкту.")


def header(title: str, subtitle: str | None = None):
    st.markdown(f"## {title}")
    if subtitle:
        st.caption(subtitle)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


# ---------------------------------------------------------------- графіки

def _base(chart: alt.Chart, height: int) -> alt.Chart:
    return chart.properties(height=height).configure_axis(
        labelFontSize=11, titleFontSize=12, gridColor="#eef0f4", domainColor="#c9d0dc"
    ).configure_view(strokeWidth=0).configure_legend(labelFontSize=11, titleFontSize=11, orient="bottom")


def bar_chart(df: pd.DataFrame, x: str, y: str, highlight: list[str] | None = None, height: int = 320,
              fmt: str = ".2f", horizontal: bool = True) -> alt.Chart:
    """Стовпчики з підписами значень; highlight — підсвічені категорії."""
    d = df.copy()
    d["_color"] = d[x].isin(highlight or []).map({True: "виділено", False: "інші"})
    color = alt.Color("_color:N", scale=alt.Scale(domain=["виділено", "інші"], range=[MAIN, GREY]), legend=None)
    order = alt.EncodingSortField(field=y, op="max", order="descending")   # у шарах дозволені лише min/max/count
    if horizontal:
        bars = alt.Chart(d).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y(f"{x}:N", sort=order, title=None, axis=alt.Axis(labelLimit=320)), x=alt.X(f"{y}:Q", title=y, axis=alt.Axis(tickCount=8)), color=color,
            tooltip=[x, alt.Tooltip(f"{y}:Q", format=fmt)])
        text = bars.mark_text(align="left", dx=4, fontSize=11, color="#333").encode(
            text=alt.Text(f"{y}:Q", format=fmt), color=alt.value("#333"))
        h = max(height, 28 * len(d))
    else:
        bars = alt.Chart(d).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X(f"{x}:N", sort=order, title=None, axis=alt.Axis(labelAngle=-25)),
            y=alt.Y(f"{y}:Q", title=y), color=color, tooltip=[x, alt.Tooltip(f"{y}:Q", format=fmt)])
        text = bars.mark_text(dy=-6, fontSize=11).encode(text=alt.Text(f"{y}:Q", format=fmt), color=alt.value("#333"))
        h = height
    return _base(alt.layer(bars, text), h)


def line_chart(df: pd.DataFrame, x: str, y: str, series: str, height: int = 320, rules: list[float] | None = None,
               y_title: str | None = None, x_title: str | None = None, dashed: list[str] | None = None) -> alt.Chart:
    """Лінії по серіях (довгий формат); rules — вертикальні позначки подій."""
    integer_x = pd.api.types.is_integer_dtype(df[x]) or bool((df[x] % 1 == 0).all())
    axis_x = alt.Axis(tickCount=10, format="d", tickMinStep=1) if integer_x else alt.Axis(tickCount=10)
    enc = dict(x=alt.X(f"{x}:Q", title=x_title or x, axis=axis_x), y=alt.Y(f"{y}:Q", title=y_title or y, scale=alt.Scale(zero=False)),
               color=alt.Color(f"{series}:N", title=None), tooltip=[series, alt.Tooltip(f"{x}:Q"),
                                                                    alt.Tooltip(f"{y}:Q", format=".2f")])
    if dashed:
        enc["strokeDash"] = alt.condition(alt.FieldOneOfPredicate(field=series, oneOf=dashed),
                                          alt.value([5, 4]), alt.value([1, 0]))
    few_points = df[x].nunique() <= 30            # мало точок — показуємо маркери
    layers = [alt.Chart(df).mark_line(strokeWidth=2, point=few_points).encode(**enc)]
    if rules:
        layers.append(alt.Chart(pd.DataFrame({x: rules})).mark_rule(color="#888", strokeDash=[4, 4]).encode(x=f"{x}:Q"))
    return _base(alt.layer(*layers), height)


def show(chart: alt.Chart):
    st.altair_chart(chart, width="stretch")


def metric_row(items: list[tuple[str, str, str | None]]):
    """Ряд карток: (назва, значення, підпис-дельта або None)."""
    cols = st.columns(len(items))
    for col, (name, value, delta) in zip(cols, items):
        # підпис зі знаком — зміна (зелена/червона стрілка); інакше — нейтральна довідка без стрілки
        signed = bool(delta) and delta.lstrip()[:1] in ("+", "-", "−")
        col.metric(name, value, delta, border=True, delta_color="normal" if signed else "off",
                   delta_arrow="auto" if signed else "off")
