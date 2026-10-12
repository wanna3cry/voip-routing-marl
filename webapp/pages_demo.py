"""Інтерактивні демонстрації: навчання наживо, покрокове порівняння, генератор ринку."""
from __future__ import annotations

import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from agents.reward import RewardWeights, expected_reward
from env.metrics import draw_answer_rate, draw_retail_rate, generate_carrier_profiles
from webapp import demo
from webapp.ui import ACCENT, MAIN, RESULTS, header, line_chart, metric_row, show


def page_live_training():
    header("Навчання наживо", "IPPO вчиться з нуля на малому ринку; після кожного епізоду евристики проходять той самий ринок")
    with st.container(border=True):
        c = st.columns([1, 1, 1, 1, 1.2])
        n_dir = c[0].number_input("Напрямків (агентів)", 2, 15, 6)
        n_car = c[1].number_input("Carriers", 4, 20, 10)
        n_ep = c[2].number_input("Епізодів", 20, 300, 80, step=10)
        seed = c[3].number_input("Seed", 0, 999, 0)
        c[4].write("")
        start = c[4].button("Почати навчання", type="primary", width="stretch")
    if not start:
        return

    progress, chart, cards = st.progress(0.0), st.empty(), st.empty()
    rows, started = [], time.time()
    for row in demo.live_training(int(n_dir), int(n_car), 60, int(n_ep), int(seed)):
        rows.append(row)
        df = pd.DataFrame(rows).set_index("episode")
        smooth = df[["ippo", "lcr", "lcr_floor"]].rolling(10, min_periods=1).mean().reset_index()
        long = smooth.melt("episode", var_name="стратегія", value_name="ц/виклик")
        long["стратегія"] = long["стратегія"].map({"ippo": "IPPO", "lcr": "LCR", "lcr_floor": "LCR з порогом ASR"})
        chart.altair_chart(line_chart(long, "episode", "ц/виклик", "стратегія", x_title="епізод",
                                      y_title="ц/виклик (ковзне середнє 10)", height=340), width="stretch")
        progress.progress(row["episode"] / n_ep, text=f"Епізод {row['episode']} / {n_ep} · ентропія політики "
                                                       f"{row['entropy']:.2f} · {time.time() - started:.0f} с")
    tail = pd.DataFrame(rows).tail(20)
    with cards.container():
        metric_row([("IPPO, останні 20 епізодів", f"{tail['ippo'].mean():.2f}", None),
                    ("LCR", f"{tail['lcr'].mean():.2f}", None),
                    ("LCR з порогом ASR", f"{tail['lcr_floor'].mean():.2f}",
                     f"IPPO {tail['ippo'].mean() - tail['lcr_floor'].mean():+.2f}")])


def page_step_by_step():
    header("Покрокове порівняння", "навчена модель і евристика маршрутизують однакові виклики на однаковому ринку")
    agent = st.session_state.get("trained_agent")
    if agent is None:
        agent = demo.load_trained_agent(RESULTS / "marl_final_agent.pt")
        st.session_state["trained_agent"] = agent
    if agent is None:
        st.info("Немає results/marl_final_agent.pt: запустіть experiments/train_marl.py.")
        return

    with st.container(border=True):
        c = st.columns([1.3, 1, 0.6, 0.6, 0.6, 0.8, 0.8])
        baseline = c[0].selectbox("Порівняти з", list(demo.BASELINES), index=1)
        market = c[1].number_input("Ринок (seed)", 5000, 9999, 5000)
        key = (baseline, market)
        if "sim" not in st.session_state or st.session_state.get("sim_key") != key:
            st.session_state["sim"] = demo.SideBySideSimulation(agent, baseline, int(market))
            st.session_state["sim_key"] = key
        sim: demo.SideBySideSimulation = st.session_state["sim"]
        for col, n in zip(c[2:5], (1, 10, 50)):
            col.write("")
            if col.button(f"+{n}", width="stretch"):
                sim.step(n)
        c[5].write("")
        if c[5].button("До кінця", width="stretch"):
            sim.step(200)
        c[6].write("")
        if c[6].button("Заново", width="stretch"):
            st.session_state["sim"] = sim = demo.SideBySideSimulation(agent, baseline, int(market))

    st.progress(sim.t / 200, text=f"Крок {sim.t} / 200")
    if sim.t == 0:
        st.caption("Натисніть +1, +10 або +50 кроків.")
        return
    s = sim.summary()
    rl, b = s.loc["IPPO"], s.loc[baseline]
    metric_row([
        ("IPPO, €", f"{rl['результат, €']:.2f}", f"{rl['результат, €'] - b['результат, €']:+.2f} €"),
        (f"{baseline}, €", f"{b['результат, €']:.2f}", None),
        ("ASR IPPO / евристики", f"{rl['ASR']:.1%} / {b['ASR']:.1%}", None),
        ("Збої мережі IPPO / евристики", f"{rl['збої мережі']:.1%} / {b['збої мережі']:.1%}", None),
    ])
    t1, t2, t3 = st.tabs(["Накопичений результат", "Завантаження carriers", "Таблиця"])
    with t1:
        hist = pd.DataFrame(sim.history)
        long = hist.melt("крок", var_name="стратегія", value_name="€")
        long["стратегія"] = long["стратегія"].str.replace(", €", "", regex=False)
        show(line_chart(long, "крок", "€", "стратегія", height=320, y_title="накопичений результат, €"))
    table = sim.carriers_table()
    with t2:
        d = table[["завантаження IPPO, %", f"завантаження {baseline}, %"]].reset_index().melt(
            "carrier", var_name="стратегія", value_name="%")
        d["стратегія"] = d["стратегія"].str.replace("завантаження ", "").str.replace(", %", "")
        bars = alt.Chart(d).mark_bar().encode(
            x=alt.X("carrier:O", title="carrier"), xOffset="стратегія:N", y=alt.Y("%:Q", title="завантаження каналів, %"),
            color=alt.Color("стратегія:N", title=None, scale=alt.Scale(range=[MAIN, ACCENT])),
            tooltip=["carrier", "стратегія", alt.Tooltip("%:Q", format=".1f")])
        rule = alt.Chart(pd.DataFrame({"y": [70]})).mark_rule(color="#888", strokeDash=[4, 4]).encode(y="y:Q")
        show(alt.layer(bars, rule).properties(height=320).configure_legend(orient="bottom").configure_view(strokeWidth=0))
        st.caption("Пунктир: 70% каналів, вище якість маршруту падає.")
    with t3:
        st.dataframe(table, height=420, width="stretch")


def page_market():
    header("Генератор ринку", "пул carriers і тариф напрямку для заданого seed")
    c = st.columns([1, 3])
    seed = c[0].number_input("Ринок (seed)", min_value=0, max_value=100_000, value=1000, step=1)
    rng = np.random.default_rng(int(seed))
    profiles = generate_carrier_profiles(25, rng)
    retail = draw_retail_rate(profiles, rng)
    answer = draw_answer_rate(rng)
    w = RewardWeights()
    table = pd.DataFrame([{
        "carrier": p.carrier_id, "ціна, €/хв": p.base_price, "маржа, €/хв": retail - p.base_price,
        "NER": p.base_ner, "ASR": p.base_ner * answer, "ACD, с": int(p.base_acd), "PDD, мс": int(p.base_pdd),
        "канали": p.capacity,
        "E[результат], ц/виклик": expected_reward(retail - p.base_price, p.base_ner, answer, p.base_acd, p.base_pdd, w),
    } for p in profiles]).set_index("carrier")
    best = table["E[результат], ц/виклик"].idxmax()
    with c[1]:
        metric_row([("Тариф напрямку, €/хв", f"{retail:.4f}", None), ("P(відповідь)", f"{answer:.2f}", None),
                    ("Збиткових carriers", f"{(table['маржа, €/хв'] < 0).sum()} / 25", None),
                    ("Найкращий за очікуванням", f"carrier {best}", None)])
    left, right = st.columns([3, 2])
    left.dataframe(table, height=460, width="stretch", column_config={
        "ціна, €/хв": st.column_config.NumberColumn(format="%.4f"), "маржа, €/хв": st.column_config.NumberColumn(format="%+.4f"),
        "NER": st.column_config.ProgressColumn(min_value=0.5, max_value=1.0, format="%.3f"),
        "ASR": st.column_config.NumberColumn(format="%.3f"),
        "E[результат], ц/виклик": st.column_config.NumberColumn(format="%.2f")})
    d = table.reset_index().rename(columns={"ціна, €/хв": "price", "E[результат], ц/виклик": "value"})
    scatter = alt.Chart(d).mark_circle(size=110, stroke="#333", strokeWidth=0.4).encode(
        x=alt.X("price:Q", scale=alt.Scale(zero=False), title="ціна carrier, €/хв"),
        y=alt.Y("NER:Q", scale=alt.Scale(zero=False), title="NER"),
        color=alt.Color("value:Q", scale=alt.Scale(scheme="redyellowgreen", domainMid=0), title="E[результат], ц/виклик"),
        tooltip=["carrier", alt.Tooltip("price:Q", format=".4f", title="ціна, €/хв"), alt.Tooltip("NER:Q", format=".3f"),
                 alt.Tooltip("value:Q", format=".2f", title="E[результат], ц/виклик")])
    rule = alt.Chart(pd.DataFrame({"price": [retail]})).mark_rule(color="#888", strokeDash=[4, 4]).encode(x="price:Q")
    with right:
        st.altair_chart(alt.layer(scatter, rule).properties(height=420).configure_view(strokeWidth=0)
                        .configure_legend(orient="bottom"), width="stretch")
        st.caption("Пунктир: тариф напрямку. Праворуч від нього carriers збиткові.")
