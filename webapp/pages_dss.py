"""СППР: панель моніторингу, оператор (HITL), план маршрутів, аудит, економіка, пояснення, продуктивність."""
from __future__ import annotations

import json
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from ops.directions import agent_index, carrier_name, direction_meta
from ops.economics import economic_effect
from ops.feedback import ACTION_TEXT
from webapp.ui import ACCENT, BAD, MAIN, RESULTS, header, label, line_chart, load, metric_row, missing, pct, show

SCENARIO_TEXT = {"stationary": "стаціонарний", "quality_drop": "деградація якості", "peak_load": "пікове навантаження"}


def _dss():
    return st.session_state.get("dss")


def _new_session(**kwargs):
    from service.dss import RoutingDSS
    st.session_state["dss"] = RoutingDSS(**kwargs)
    st.session_state["dss_params"] = kwargs


# ---------------------------------------------------------------- моніторинг

def page_monitoring():
    header("Панель моніторингу СППР", "трафік із симулятора проходить через усі підсистеми: вибір маршруту, план, метрики, сповіщення, аудит")
    if not (RESULTS / "marl_final_agent.pt").exists():
        missing("experiments/train_marl.py")
        return

    with st.expander("Параметри сесії", expanded=_dss() is None):
        c = st.columns(5)
        seed = c[0].number_input("Ринок (seed)", 5000, 9999, 5000, key="m_seed")
        scenario = c[1].selectbox("Сценарій", list(SCENARIO_TEXT), format_func=SCENARIO_TEXT.get, key="m_sc")
        coord = c[2].selectbox("Узгодження агентів", ["arbiter", "none"],
                               format_func={"arbiter": "координатор пулу", "none": "без координатора"}.get, key="m_coord")
        floor = c[3].selectbox("Поріг ASR", [None, 0.45, 0.5, 0.55], format_func=lambda x: "немає" if x is None else f"{x:.0%}",
                               key="m_floor")
        online = c[4].toggle("Дообучення онлайн", key="m_online")
        commit = st.toggle("Зобов'язання за обсягом: 5% трафіку на GW05 і GW12", key="m_commit")
        if st.button("Запустити нову сесію", type="primary"):
            _new_session(market_seed=int(seed), scenario=scenario, coordination=coord, asr_floor=floor,
                         online_update=online, commitments={5: 0.05, 12: 0.05} if commit else None)

    dss = _dss()
    if dss is None:
        st.caption("Запустіть сесію, щоб побачити роботу системи.")
        return

    c = st.columns([0.7, 0.7, 0.7, 0.9, 3])
    for col, n in zip(c[:3], (1, 10, 50)):
        if col.button(f"+{n} крок" if n == 1 else f"+{n} кроків", width="stretch", disabled=dss.finished):
            dss.step(n)
    if c[3].button("До кінця", width="stretch", disabled=dss.finished):
        dss.step(200)
    c[4].progress(dss.t / 200, text=f"Крок {dss.t} / 200 · сценарій: {SCENARIO_TEXT[dss.scenario]} · "
                                     f"модель {dss.model_version}")

    k = dss.kpis()
    metric_row([
        ("Результат IPPO, €", f"{k['результат IPPO, €']:.2f}", f"{k['ефект, €']:+.2f} € до евристики"),
        ("ASR", pct(k["ASR"]), None),
        ("Збої мережі", pct(k["збої мережі"]), None),
        ("Failover", pct(k["failover"]), None),
        ("Сповіщень", str(k["сповіщень"]), None),
        ("Час рішення p95", f"{k['час рішення p95, мс']:.1f} мс", f"тайм-аутів: {k['тайм-аутів']}"),
    ])

    tabs = st.tabs(["Динаміка", "Напрямки", "Carriers", "Сповіщення", "План маршрутів", "Оператор", "Аудит"])
    with tabs[0]:
        if dss.series:
            s = pd.DataFrame(dss.series)
            long = s.melt("крок", value_vars=["IPPO, ц/виклик", "LCR з порогом ASR, ц/виклик"], var_name="стратегія",
                          value_name="ц/виклик")
            long["ц/виклик"] = long.groupby("стратегія")["ц/виклик"].transform(lambda x: x.rolling(10, min_periods=1).mean())
            long["стратегія"] = long["стратегія"].str.replace(", ц/виклик", "")
            rules = {"quality_drop": [100], "peak_load": [50, 150]}.get(dss.scenario)
            show(line_chart(long, "крок", "ц/виклик", "стратегія", height=300, rules=rules,
                            y_title="ц/виклик (ковзне середнє 10)"))
            st.caption("LCR з порогом ASR працює паралельно на копії того самого ринку як тіньовий орієнтир.")
        else:
            st.caption("Ще немає кроків.")

    with tabs[1]:
        d = dss.directions_table()
        st.dataframe(d, width="stretch", height=420, column_config={
            "ASR": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
            "збої мережі": st.column_config.NumberColumn(format="percent"),
            "прибуток, ц/виклик": st.column_config.NumberColumn(format="%.2f"),
            "тариф, €/хв": st.column_config.NumberColumn(format="%.4f")})
        direction = st.selectbox("Рекомендація для напрямку", dss.agents,
                                 format_func=lambda a: f"{direction_meta(agent_index(a))[1]} (+{direction_meta(agent_index(a))[0]})")
        rec = dss.recommend(direction)
        st.dataframe(pd.DataFrame(rec["chain"]).assign(пріоритет=[1, 2, 3][:len(rec["chain"])]).set_index("пріоритет").rename(columns={
            "gateway": "шлюз", "probability": "ймовірність", "price_eur_per_min": "ціна, €/хв",
            "margin_eur_per_min": "маржа, €/хв", "asr": "ASR"}).drop(columns="carrier_id"), width="stretch",
            column_config={"ймовірність": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent")})
        st.caption(f"Тариф напрямку {rec['retail_eur_per_min']:.4f} €/хв · рішення за {rec['latency_ms']:.2f} мс")

    with tabs[2]:
        cars = dss.carriers_table()
        if dss.scenario != "quality_drop":
            cars = cars.drop(columns="деградував")
        if st.toggle("Лише carriers з трафіком", value=True):
            cars = cars[cars["частка трафіку"] > 0]
        st.dataframe(cars, width="stretch", height=440, column_config={
            "завантаження": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
            "частка трафіку": st.column_config.ProgressColumn(min_value=0, max_value=max(0.01, float(cars["частка трафіку"].max())),
                                                              format="percent"),
            "ціна, €/хв": st.column_config.NumberColumn(format="%.4f"),
            "ASR (вікно)": st.column_config.NumberColumn(format="%.3f"),
            "NER (вікно)": st.column_config.NumberColumn(format="%.3f"),
            "PDD (вікно), мс": st.column_config.NumberColumn(format="%.0f")})

    with tabs[3]:
        al = dss.alerts_table()
        if al.empty:
            st.success("Аномалій не виявлено.")
        else:
            counts = al["kind"].value_counts()
            st.caption(" · ".join(f"{k}: {v}" for k, v in counts.items()))
            st.dataframe(al[["step", "severity", "message"]].rename(columns={
                "step": "крок", "severity": "рівень", "message": "сповіщення"}), width="stretch", height=380,
                hide_index=True)

    with tabs[4]:
        plan = dss.replanner.plan
        c = st.columns([1, 1, 1, 1.4])
        c[0].metric("Версія плану", plan.version)
        c[1].metric("Перераховано напрямків", len(plan.recomputed))
        c[2].metric("Перерахунок кожні", f"{dss.replanner.interval_steps} кроків")
        if c[3].button("Перерахувати всі напрямки зараз"):
            with dss.lock:
                dss.replanner.replan(dss.t, dss.obs, force_all=True)
                dss.selector.fallback_plan = dss.replanner.plan.chains()
            plan = dss.replanner.plan
        entries = pd.DataFrame([e.__dict__ for e in plan.entries]).sort_values(["direction", "priority"],
                                                                               key=lambda s: s.map(agent_index) if s.name == "direction" else s)
        st.dataframe(entries[["prefix", "name", "priority", "gateway", "share", "price_eur_per_min", "expected_asr"]].rename(columns={
            "prefix": "префікс", "name": "напрямок", "priority": "пріоритет", "gateway": "шлюз", "share": "частка",
            "price_eur_per_min": "ціна, €/хв", "expected_asr": "ASR"}), width="stretch", height=360, hide_index=True,
            column_config={"частка": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
                           "ціна, €/хв": st.column_config.NumberColumn(format="%.4f"),
                           "ASR": st.column_config.NumberColumn(format="%.3f")})
        d = st.columns(3)
        d[0].download_button("CSV (LCR-таблиця)", plan.to_csv(), f"route_plan_v{plan.version}.csv", "text/csv",
                             width="stretch")
        d[1].download_button("Kamailio dr_rules", plan.to_kamailio_dr_rules(), f"dr_rules_v{plan.version}.csv", "text/csv",
                             width="stretch")
        d[2].download_button("JSON", plan.to_json(), f"route_plan_v{plan.version}.json", "application/json",
                             width="stretch")

    with tabs[5]:
        with st.form("feedback"):
            c = st.columns([1.6, 1, 1.2, 2])
            direction = c[0].selectbox("Напрямок", dss.agents, format_func=lambda a: direction_meta(agent_index(a))[1])
            carrier = c[1].selectbox("Carrier", list(range(dss.n_carriers)), format_func=carrier_name)
            action = c[2].selectbox("Дія", list(ACTION_TEXT), format_func=ACTION_TEXT.get)
            comment = c[3].text_input("Коментар")
            if st.form_submit_button("Зберегти рішення оператора", type="primary"):
                need_carrier = action in ("block", "unblock", "pin")
                dss.feedback.add(action, direction, carrier if need_carrier else None, "оператор", comment=comment)
                dss.feedback.apply_to(dss.constraints)
                st.toast(f"{ACTION_TEXT[action]}: {direction_meta(agent_index(direction))[1]}")
        rate = dss.feedback.acceptance_rate()
        c = st.columns(3)
        c[0].metric("Заблоковано пар напрямок-carrier", len(dss.constraints.blocked))
        c[1].metric("Закріплених маршрутів", len(dss.constraints.pinned))
        c[2].metric("Прийнято рекомендацій", "—" if rate is None else pct(rate))
        rows = dss.feedback.rows()
        if rows:
            fb = pd.DataFrame(rows)
            fb["action"] = fb["action"].map(ACTION_TEXT)
            fb["carrier"] = fb["carrier"].map(lambda x: carrier_name(int(x)) if pd.notna(x) else "")
            st.dataframe(fb[["ts", "operator", "action", "direction", "carrier", "comment"]].rename(columns={
                "ts": "час", "operator": "хто", "action": "дія", "direction": "напрямок", "carrier": "carrier",
                "comment": "коментар"}), width="stretch", hide_index=True)

    with tabs[6]:
        tail = dss.audit.tail(300)
        if tail:
            a = pd.DataFrame(tail)
            a["маршрут"] = a["chain"].map(lambda ch: " → ".join(carrier_name(c) for c in ch))
            cols = ["step", "direction", "маршрут", "source", "latency_ms", "carrier_id", "failover", "outcome",
                    "profit_cents", "obs_sha1", "decision_id"]
            st.dataframe(a[[c for c in cols if c in a]].rename(columns={
                "step": "крок", "direction": "напрямок", "source": "джерело", "latency_ms": "мс",
                "carrier_id": "фактичний carrier", "outcome": "результат", "profit_cents": "прибуток, ц"}),
                width="stretch", height=360, hide_index=True)
            c = st.columns([1, 1, 2])
            if c[0].button("Перевірити відтворюваність"):
                r = dss.replay_audit(100)
                (st.success if r["перевірено"] == r["відтворено"] else st.error)(
                    f"Відтворено {r['відтворено']} з {r['перевірено']} останніх рішень політики")
            c[1].download_button("Журнал JSONL", "\n".join(json.dumps(r, ensure_ascii=False) for r in dss.audit.records),
                                 "audit_log.jsonl", "application/json")


# ---------------------------------------------------------------- економіка

def page_economics():
    header("Економічний ефект", "приріст результату IPPO над LCR з порогом ASR з парного порівняння на 30 ринках")
    stats, base = load("marl_stats.json"), load("marl_baseline_reference.json")
    if not stats or not base:
        missing("experiments/marl_stats.py")
        return
    s = stats["ippo_stochastic_vs_lcr_asr_floor"]
    with st.container(border=True):
        c = st.columns(3)
        volume = c[0].number_input("Спроб викликів на добу", 1_000, 50_000_000, 20_000, step=5_000)
        impl = c[1].number_input("Впровадження, €", 0, 5_000_000, 60_000, step=5_000)
        opex = c[2].number_input("Експлуатація, €/міс", 0, 1_000_000, 3_000, step=500)
    e = economic_effect(s["mean_diff_cents"], tuple(s["ci95"]), volume, impl, opex,
                        baseline_cents=base["lcr_asr_floor"]["mean_step_reward"])
    metric_row([
        ("Ефект, €/міс", f"{e.monthly_gain_eur:,.0f}".replace(",", " "),
         f"95% ДІ {e.monthly_gain_ci_eur[0]:,.0f} – {e.monthly_gain_ci_eur[1]:,.0f}".replace(",", " ")),
        ("Ефект, €/рік", f"{e.annual_gain_eur:,.0f}".replace(",", " "), None),
        ("Окупність", "—" if e.payback_months is None else f"{e.payback_months:.1f} міс", None),
        ("ROI першого року", "—" if e.roi_first_year is None else pct(e.roi_first_year), None),
        ("Приріст до LCR з порогом", "—" if e.relative_uplift is None else f"{e.relative_uplift:+.0%}", None),
    ])
    months = np.arange(0, 25)
    lo, hi = e.monthly_gain_ci_eur
    df = pd.DataFrame({"місяць": months, "оцінка": e.monthly_gain_eur * months - impl,
                       "нижня межа": lo * months - impl, "верхня межа": hi * months - impl})
    band = alt.Chart(df).mark_area(opacity=0.18, color=MAIN).encode(x=alt.X("місяць:Q"), y=alt.Y("нижня межа:Q", title="накопичений ефект, €"),
                                                                    y2="верхня межа:Q")
    line = alt.Chart(df).mark_line(color=MAIN, strokeWidth=2.5).encode(x="місяць:Q", y="оцінка:Q",
                                                                       tooltip=["місяць", alt.Tooltip("оцінка:Q", format=",.0f")])
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#888").encode(y="y:Q")
    show(alt.layer(band, line, zero).properties(height=320).configure_view(strokeWidth=0))
    st.caption(f"Δ = {s['mean_diff_cents']:+.2f} ц на спробу виклику, 95% ДІ [{s['ci95'][0]:+.2f}; {s['ci95'][1]:+.2f}]. "
               "Прогноз переносить результат симулятора на реальний трафік і потребує перевірки на CDR оператора.")


# ---------------------------------------------------------------- пояснення

def page_llm():
    from llm.coordinator import LLMCoordinator, RoutingDecisionContext
    header("Пояснення рішень", "рішення приймає IPPO; мовна модель пояснює вже прийняте рішення")
    coordinator = LLMCoordinator()
    st.caption("Claude API: " + ("підключено" if coordinator.is_available else "немає ANTHROPIC_API_KEY, шаблонне пояснення"))
    dss = _dss()
    source = st.segmented_control("Джерело рішення", ["Сесія моніторингу", "Датасет"],
                                  default="Сесія моніторингу" if dss and dss.audit.records else "Датасет")
    ctx, shown = None, None
    if source == "Сесія моніторингу":
        if not dss or not dss.audit.records:
            st.info("Запустіть сесію на сторінці «Моніторинг» і зробіть кілька кроків.")
            return
        done = [r for r in dss.audit.records if "outcome" in r][-200:]
        rec = st.selectbox("Рішення", done[::-1], format_func=lambda r: f"крок {r['step']} · {direction_meta(agent_index(r['direction']))[1]}"
                                                                       f" · {carrier_name(r['carrier_id'])} · {r['outcome']}")
        retail = dss.env.retail_rates[rec["direction"]]
        prof = dss.env.carrier_profiles
        c = rec["carrier_id"]
        from ops.audit import decode_obs
        obs = decode_obs(rec["obs_b64"]).reshape(dss.n_carriers, 5)
        ctx = RoutingDecisionContext(
            direction_id=f"{direction_meta(agent_index(rec['direction']))[1]} (+{direction_meta(agent_index(rec['direction']))[0]})",
            chosen_carrier_id=c, price_eur_per_min=prof[c].base_price, retail_eur_per_min=retail,
            asr=float(obs[c, 1]), acd_sec=float(obs[c, 2] * 600), pdd_ms=float(obs[c, 3] * 6000), failover=rec["failover"],
            alternative_carriers=[{"carrier_id": a, "price": prof[a].base_price, "asr": float(obs[a, 1])} for a in rec["chain"] if a != c],
            call_succeeded=rec["outcome"] == "answered", profit_cents=rec["profit_cents"], outcome=rec["outcome"])
        shown = pd.Series({"напрямок": ctx.direction_id, "ланцюжок": " → ".join(carrier_name(x) for x in rec["chain"]),
                           "фактичний carrier": carrier_name(c), "failover": rec["failover"], "результат": rec["outcome"],
                           "прибуток, ц": rec["profit_cents"], "джерело рішення": rec["source"]})
    else:
        path = RESULTS / "call_log.csv"
        if not path.exists():
            missing("experiments/generate_dataset.py")
            return
        preview = pd.read_csv(path, nrows=3000)
        idx = st.number_input("Рядок датасету", 0, len(preview) - 1, 0)
        row = preview.iloc[int(idx)]
        same = preview[(preview["episode"] == row["episode"]) & (preview["step"] == row["step"])]
        alts = same[same["carrier_id"] != row["carrier_id"]].drop_duplicates("carrier_id").head(3)
        ctx = RoutingDecisionContext(
            direction_id=str(row["direction_id"]), chosen_carrier_id=int(row["carrier_id"]),
            price_eur_per_min=float(row["price_eur_per_min"]), retail_eur_per_min=float(row["retail_eur_per_min"]),
            asr=float(row["asr"]), acd_sec=float(row["acd_sec"]), pdd_ms=float(row["pdd_ms"]), failover=bool(row["failover"]),
            alternative_carriers=[{"carrier_id": int(r["carrier_id"]), "price": float(r["price_eur_per_min"]), "asr": float(r["asr"])}
                                  for _, r in alts.iterrows()],
            call_succeeded=bool(row["call_succeeded"]), profit_cents=float(row["profit_cents"]), outcome=str(row["outcome"]))
        shown = row
    left, right = st.columns([1, 1.3])
    left.dataframe(shown.to_frame("значення").astype(str), width="stretch")
    with right:
        if st.button("Пояснити рішення", type="primary"):
            with st.spinner("Генерація..."):
                st.session_state["llm_text"] = coordinator.explain_decision(ctx)
        if st.session_state.get("llm_text"):
            with st.container(border=True):
                st.write(st.session_state["llm_text"])


# ---------------------------------------------------------------- продуктивність

def page_performance():
    header("Продуктивність", "затримка рішень і пропускна здатність прототипу")
    data = load("throughput.json")
    if data:
        sel, full = data["selector_batch30"], data["dss_full_step_30_calls"]
        api = data.get("api_route")
        metric_row([
            ("Рішень/с (пакет 30)", f"{sel['decisions_per_s']:,.0f}".replace(",", " "), f"p99 {sel['p99_ms']:.2f} мс"),
            ("Повний цикл СППР, викликів/с", f"{full['calls_per_s']:,.0f}".replace(",", " "), f"p95 {full['p95_ms']:.1f} мс"),
            ("REST /route, запитів/с", "—" if not api else f"{api['requests_per_s']:,.0f}".replace(",", " "),
             None if not api else f"p95 {api['p95_ms']:.1f} мс"),
        ])
        sc = pd.DataFrame(data["inference_scaling"]).T.reset_index().rename(columns={"index": "пакет"})
        sc["пакет"] = sc["пакет"].astype(int)
        chart = alt.Chart(sc).mark_line(point=True, color=MAIN).encode(
            x=alt.X("пакет:Q", scale=alt.Scale(type="log"), title="викликів в одному пакеті"),
            y=alt.Y("decisions_per_s:Q", scale=alt.Scale(type="log"), title="рішень/с"),
            tooltip=["пакет", alt.Tooltip("decisions_per_s:Q", format=",.0f"), alt.Tooltip("p95_ms:Q", format=".2f")])
        show(chart.properties(height=280).configure_view(strokeWidth=0))
        st.caption(f"Виміряно: {data['machine']['processor']} · Python {data['machine']['python']} · torch {data['machine']['torch']}, 1 потік")
    else:
        missing("experiments/benchmark_throughput.py")

    if st.button("Виміряти на цьому комп'ютері (200 пакетів)"):
        from service.dss import RoutingDSS
        dss = RoutingDSS()
        ms = []
        for _ in range(220):
            t = time.perf_counter()
            dss.selector.decide(dss.obs)
            ms.append((time.perf_counter() - t) * 1000)
        ms = np.array(ms[20:])
        st.success(f"Пакет 30 рішень: p50 {np.percentile(ms, 50):.2f} мс, p95 {np.percentile(ms, 95):.2f} мс, "
                   f"{30 / ms.mean() * 1000:,.0f} рішень/с".replace(",", " "))
