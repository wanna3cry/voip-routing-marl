"""Сторінки результатів експериментів."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from webapp.ui import (ACCENT, BAD, GOOD, GREY, MAIN, RESULTS, bar_chart, header, label, line_chart, load,
                       metric_row, missing, pct, show)

METRIC_COLUMNS = {
    "mean_step_reward": "результат, ц/виклик", "std_episode_mean": "розкид між ринками",
    "mean_profit_cents": "прибуток, ц/виклик", "asr": "ASR", "network_fail_rate": "збої мережі",
    "failover_rate": "failover", "loss_making_share": "збиткові маршрути",
    "mean_decision_time_ms": "час рішення, мс",
}
SHARE_COLUMNS = ("ASR", "збої мережі", "failover", "збиткові маршрути")


def metrics_table(rows: dict[str, dict]) -> pd.DataFrame:
    df = pd.DataFrame({label(k): {c: v.get(c) for c in METRIC_COLUMNS if c in v} for k, v in rows.items()}).T
    df = df.rename(columns=METRIC_COLUMNS).astype(float)
    return df.sort_values("результат, ц/виклик", ascending=False)


def table(df: pd.DataFrame, height: int | None = None):
    """Таблиця з форматуванням: частки у відсотках, решта з двома знаками."""
    cfg = {c: st.column_config.NumberColumn(c, format="percent") for c in df.columns if c in SHARE_COLUMNS}
    for c in df.columns:
        if c not in cfg and pd.api.types.is_float_dtype(df[c]):
            cfg[c] = st.column_config.NumberColumn(c, format="%.2f")
    kwargs = {"height": height} if height else {}
    st.dataframe(df, column_config=cfg, width="stretch", **kwargs)


def paired_table(stats: dict, prefix: str = "ippo_stochastic_vs_") -> pd.DataFrame:
    rows = []
    for k, v in stats.items():
        ties = v.get("ties", 0)
        rows.append({
            "порівняння": "IPPO проти " + label(k.replace(prefix, "")),
            "різниця, ц/виклик": v["mean_diff_cents"],
            "95% ДІ": f"[{v['ci95'][0]:+.2f}; {v['ci95'][1]:+.2f}]",
            "p (t-тест)": f"{v['ttest_p']:.1e}", "p (Wilcoxon)": f"{v['wilcoxon_p']:.1e}",
            "краще / нічия / гірше": f"{v['wins']} / {ties} / {v['n_markets'] - v['wins'] - ties}",
        })
    return pd.DataFrame(rows).set_index("порівняння")


# ---------------------------------------------------------------- 30 напрямків

def page_multi():
    header("30 напрямків, 25 carriers", "30 нових ринків (seeds 1000-1029), однакових для всіх стратегій")
    base, ippo = load("marl_baseline_reference.json"), load("marl_final_eval.json")
    if base is None or ippo is None:
        missing("experiments/train_marl.py")
        return
    ext = load("marl_extensions.json") or {}
    rows = {**base, **{k: v for k, v in ext.items() if not k.startswith("_")}, **ippo}
    stats = load("marl_stats.json") or {}
    floor, best = base["lcr_asr_floor"], ippo["ippo_stochastic"]
    oracle = base["myopic_oracle"]
    s_floor = stats.get("ippo_stochastic_vs_lcr_asr_floor")
    metric_row([
        ("IPPO, ц/виклик", f"{best['mean_step_reward']:.2f}", None),
        ("Проти LCR з порогом ASR", f"{best['mean_step_reward'] - floor['mean_step_reward']:+.2f} ц",
         f"{100 * (best['mean_step_reward'] / floor['mean_step_reward'] - 1):+.0f}%"),
        ("Від oracle", pct(best["mean_step_reward"] / oracle["mean_step_reward"]), None),
        ("Ринків, де IPPO краще за LCR з порогом", f"{s_floor['wins']} / {s_floor['n_markets']}" if s_floor else "—", None),
    ])

    tabs = st.tabs(["Порівняння", "Статистика", "Навчання IPPO", "Розподіл трафіку"])
    with tabs[0]:
        df = metrics_table(rows)
        bars = df["результат, ц/виклик"].rename_axis("стратегія").reset_index()
        show(bar_chart(bars, "стратегія", "результат, ц/виклик", highlight=[label("ippo_stochastic"), label("ippo_greedy")]))
        table(df)

    with tabs[1]:
        if stats:
            table(paired_table(stats))
        ep = pd.DataFrame({label(k): rows[k]["episode_means"] for k in ("ippo_stochastic", "lcr_asr_floor",
                                                                         "qbr", "myopic_oracle") if k in rows})
        ep["ринок"] = np.arange(1000, 1000 + len(ep))
        long = ep.melt("ринок", var_name="стратегія", value_name="ц/виклик")
        chart = alt.Chart(long).mark_circle(size=55, opacity=0.85).encode(
            x=alt.X("ринок:O", title="ринок (seed)"), y=alt.Y("ц/виклик:Q"),
            color=alt.Color("стратегія:N", title=None), tooltip=["ринок", "стратегія", alt.Tooltip("ц/виклик:Q", format=".2f")])
        st.markdown("**Результат на кожному з 30 ринків**")
        show(chart.properties(height=320).configure_legend(orient="bottom"))
        if ext.get("_paired"):
            st.markdown("**Інші мультиагентні методи**")
            st.dataframe(pd.DataFrame([{
                "порівняння": k.replace("_vs_", " проти ").replace("ippo", "IPPO").replace("idqn", "IDQN")
                .replace("independent_bandits", "незалежні бандити").replace("lcr_asr_floor", "LCR з порогом"),
                "різниця, ц/виклик": round(v["mean_diff"], 2),
                "95% ДІ": f"[{v['ci95'][0]:+.2f}; {v['ci95'][1]:+.2f}]",
                "p (Wilcoxon)": f"{v['wilcoxon_p']:.1e}", "краще": f"{v['wins']} / 30"}
                for k, v in ext["_paired"].items()]).set_index("порівняння"), width="stretch")

    with tabs[2]:
        curves = []
        for seed, suffix in (("42", ""), ("7", "_seed7")):
            c = load(f"marl_training_curve{suffix}.json")
            if not c:
                continue
            c = pd.DataFrame(c)
            curves.append(pd.DataFrame({"епізод": c["episode"], "ц/виклик": c["mean_reward"].rolling(20, min_periods=1).mean(),
                                        "серія": f"seed {seed}: навчальні ринки (ковзне 20)"}))
            chk = c.dropna(subset=["checkpoint_reward"]) if "checkpoint_reward" in c else pd.DataFrame()
            if len(chk):
                curves.append(pd.DataFrame({"епізод": chk["episode"], "ц/виклик": chk["checkpoint_reward"],
                                            "серія": f"seed {seed}: контрольні ринки"}))
        if curves:
            data = pd.concat(curves)
            show(line_chart(data, "епізод", "ц/виклик", "серія",
                            dashed=[s for s in data["серія"].unique() if "контрольні" in s]))
        seeds = {"42": ippo, "7": load("marl_final_eval_seed7.json")}
        st.dataframe(pd.DataFrame([{"seed навчання": s, "IPPO, ц/виклик": round(v["ippo_stochastic"]["mean_step_reward"], 2),
                                    "IPPO детермінований": round(v["ippo_greedy"]["mean_step_reward"], 2)}
                                   for s, v in seeds.items() if v]).set_index("seed навчання"), width="stretch")

    with tabs[3]:
        sc = load("scenarios.json")
        if not sc:
            missing("experiments/scenarios.py")
        else:
            stat = sc["stationary"]
            rows_q = []
            for name in ("baseline_lcr", "lcr_asr_floor", "qbr", "myopic_oracle", "ippo"):
                if name in stat:
                    for q, share in enumerate(stat[name]["traffic_by_price_quintile"]):
                        rows_q.append({"стратегія": label(name), "ціновий квінтиль carrier": f"Q{q + 1}", "частка викликів": share})
            chart = alt.Chart(pd.DataFrame(rows_q)).mark_bar().encode(
                y=alt.Y("стратегія:N", title=None), x=alt.X("частка викликів:Q", stack="normalize", axis=alt.Axis(format="%")),
                color=alt.Color("ціновий квінтиль carrier:N", scale=alt.Scale(scheme="blues"),
                                title="квінтиль ціни (Q1 найдешевші)"),
                tooltip=["стратегія", "ціновий квінтиль carrier", alt.Tooltip("частка викликів:Q", format=".1%")])
            show(chart.properties(height=260).configure_legend(orient="bottom"))
            st.dataframe(pd.DataFrame({label(n): {"частка трьох найзавантаженіших carriers": stat[n]["top3_carrier_share"]}
                                       for n in ("baseline_lcr", "lcr_asr_floor", "qbr", "myopic_oracle", "ippo")
                                       if n in stat}).T.style.format("{:.1%}"), width="stretch")


# ---------------------------------------------------------------- 1 напрямок

def page_single():
    header("1 напрямок, 15 carriers", "одноагентні методи, 30 нових ринків")
    data = load("comparison_results.json")
    if data is None:
        missing("experiments/compare_algorithms.py")
        return
    rows = {r["agent"]: r for r in data}
    df = metrics_table(rows)
    best_rl = max(("q_learning", "contextual_bandit", "dqn", "dqn_equivariant"), key=lambda k: rows[k]["mean_step_reward"])
    metric_row([
        ("Найкращий RL-метод", label(best_rl), None),
        ("Його результат, ц/виклик", f"{rows[best_rl]['mean_step_reward']:.2f}", None),
        ("LCR з порогом ASR", f"{rows['lcr_asr_floor']['mean_step_reward']:.2f}", None),
        ("Oracle", f"{rows['myopic_oracle']['mean_step_reward']:.2f}", None),
    ])
    bars = df["результат, ц/виклик"].rename_axis("стратегія").reset_index()
    show(bar_chart(bars, "стратегія", "результат, ц/виклик", highlight=[label("contextual_bandit"), label("dqn_equivariant")]))
    table(df)
    loss = load("dqn_loss_history.json")
    if loss:
        st.markdown("**Huber loss DQN під час навчання** (ковзне середнє 500 оновлень)")
        s = pd.Series(loss).rolling(500, min_periods=1).mean()
        step = max(1, len(s) // 600)
        d = pd.DataFrame({"оновлення": np.arange(len(s))[::step], "loss": s.values[::step], "серія": "DQN"})
        show(line_chart(d, "оновлення", "loss", "серія", height=240))


# ---------------------------------------------------------------- сценарії

SCENARIO_TEXT = {"stationary": "Стаціонарний трафік", "quality_drop": "Деградація якості (крок 100)",
                 "peak_load": "Пікове навантаження (кроки 50-149)"}
SCENARIO_RULES = {"stationary": [], "quality_drop": [100], "peak_load": [50, 150]}


def page_scenarios():
    header("Сценарії тестування", "ті самі 30 ринків; навчена модель не змінювалась")
    data = load("scenarios.json")
    if data is None:
        missing("experiments/scenarios.py")
        return
    scenario = st.segmented_control("Сценарій", list(data), format_func=lambda s: SCENARIO_TEXT.get(s, s),
                                    default=list(data)[0], label_visibility="collapsed") or list(data)[0]
    res = {k: v for k, v in data[scenario].items() if not k.startswith("_")}
    paired = data[scenario].get("_paired", {})
    ippo, floor = res["ippo"], res["lcr_asr_floor"]
    p = paired.get("ippo_vs_lcr_asr_floor")
    metric_row([
        ("IPPO, ц/виклик", f"{ippo['mean_step_reward']:.2f}", None),
        ("LCR з порогом ASR", f"{floor['mean_step_reward']:.2f}", None),
        ("Різниця", f"{p['mean_diff']:+.2f} ц" if p else "—",
         f"ДІ [{p['ci95'][0]:+.2f}; {p['ci95'][1]:+.2f}]" if p else None),
        ("IPPO краще на ринках", f"{p['wins']} / 30" if p else "—", None),
    ])

    tabs = st.tabs(["Стратегії", "Динаміка по кроках", "Механізми СППР", "Сповіщення"])
    with tabs[0]:
        df = metrics_table(res)
        show(bar_chart(df["результат, ц/виклик"].rename_axis("стратегія").reset_index(), "стратегія",
                       "результат, ц/виклик", highlight=[label("ippo")]))
        table(df.drop(columns=[c for c in ("розкид між ринками",) if c in df]))
    with tabs[1]:
        options = [k for k in res if "step_curve" in res[k]]
        chosen = st.multiselect("Стратегії", options, default=[k for k in ("ippo", "lcr_asr_floor", "myopic_oracle", "baseline_lcr")
                                                                if k in options], format_func=label)
        window = st.slider("Згладжування, кроків", 1, 25, 10)
        if chosen:
            curves = pd.concat([pd.DataFrame({"крок": np.arange(1, len(res[k]["step_curve"]) + 1),
                                              "ц/виклик": pd.Series(res[k]["step_curve"]).rolling(window, min_periods=1).mean(),
                                              "стратегія": label(k)}) for k in chosen])
            show(line_chart(curves, "крок", "ц/виклик", "стратегія", height=340, rules=SCENARIO_RULES.get(scenario)))
    with tabs[2]:
        names = {"ippo_chain_vs_ippo": "ланцюжок резервних маршрутів (п.2.3)",
                 "ippo_chain_arbiter_vs_ippo": "ланцюжок + координатор пулу (п.1.5)",
                 "ippo_online_vs_ippo": "інкрементальне дообучення (п.2.2)",
                 "ippo_constrained_vs_ippo": "договірні обмеження (п.2.6)",
                 "lcr_asr_floor_chain_vs_lcr_asr_floor": "ланцюжок для LCR з порогом",
                 "ippo_vs_myopic_oracle": "IPPO проти oracle"}
        st.dataframe(pd.DataFrame([{"механізм": names.get(k, k), "зміна, ц/виклик": round(v["mean_diff"], 3),
                                    "95% ДІ": f"[{v['ci95'][0]:+.2f}; {v['ci95'][1]:+.2f}]",
                                    "p (Wilcoxon)": f"{v['wilcoxon_p']:.1e}", "краще на ринках": f"{v['wins']} / 30"}
                                   for k, v in paired.items() if k != "ippo_vs_lcr_asr_floor"]).set_index("механізм"),
                     width="stretch")
        c = res.get("ippo_constrained", {})
        o = res.get("ippo_online", {})
        metric_row([
            ("Виконання зобов'язань за обсягом", pct(c["commitment_fulfilment_mean"]) if "commitment_fulfilment_mean" in c else "—", None),
            ("Зобов'язань виконано (≥95%)", pct(c["commitments_met_share"]) if "commitments_met_share" in c else "—", None),
            ("Оновлень політики онлайн", str(o.get("online_updates", "—")), None),
            ("З них відкатів", str(o.get("online_rollbacks", "—")), None),
        ])
    with tabs[3]:
        rows = []
        for name in ("ippo", "lcr_asr_floor"):
            d = res.get(name, {}).get("detector")
            if d:
                rows.append({"трафік стратегії": label(name),
                             "деградованих carriers": d["degraded_total"], "виявлено": d["detected_total"],
                             "частка виявлених": d["recall"], "медіанна затримка, кроків": d["median_delay_steps"],
                             "хибних сповіщень на 1000 викликів": d["false_carrier_alerts_per_1000_calls"]})
        if rows:
            st.dataframe(pd.DataFrame(rows).set_index("трафік стратегії"), width="stretch",
                         column_config={"частка виявлених": st.column_config.NumberColumn(format="percent")})


# ---------------------------------------------------------------- walk-forward

def page_walk_forward():
    header("Walk-forward", "один ринок живе 16 днів; модель навчається лише на минулих днях і оцінюється на наступному")
    data = load("walk_forward.json")
    if data is None:
        missing("experiments/walk_forward.py")
        return
    rows = pd.DataFrame(data["rows"])
    s, p = data["summary"], data["paired"]
    wf = p["ippo_walk_forward_vs_ippo_frozen"]
    metric_row([
        ("IPPO без змін", f"{s['ippo_frozen']:.2f}", None),
        ("IPPO walk-forward", f"{s['ippo_walk_forward']:.2f}", f"{wf['mean_diff']:+.2f} ц"),
        ("LCR з порогом ASR", f"{s['lcr_asr_floor']:.2f}", None),
        ("Oracle", f"{s['myopic_oracle']:.2f}", None),
    ])
    market = st.segmented_control("Базовий ринок", sorted(rows["base_market"].unique()), default=sorted(rows["base_market"].unique())[0])
    sub = rows[rows["base_market"] == market] if market is not None else rows
    long = sub.melt(id_vars=["day"], value_vars=["ippo_frozen", "ippo_walk_forward", "lcr_asr_floor", "myopic_oracle"],
                    var_name="стратегія", value_name="ц/виклик")
    long["стратегія"] = long["стратегія"].map({"ippo_frozen": "IPPO без змін", "ippo_walk_forward": "IPPO walk-forward",
                                               "lcr_asr_floor": label("lcr_asr_floor"), "myopic_oracle": "Oracle"})
    show(line_chart(long, "day", "ц/виклик", "стратегія", x_title="день", height=330))
    st.dataframe(pd.DataFrame([{"порівняння": k.replace("_vs_", " проти ").replace("ippo_walk_forward", "IPPO walk-forward")
                               .replace("ippo_frozen", "IPPO без змін").replace("lcr_asr_floor", "LCR з порогом"),
                                "різниця, ц/виклик": round(v["mean_diff"], 3),
                                "95% ДІ": f"[{v['ci95'][0]:+.2f}; {v['ci95'][1]:+.2f}]", "p (Wilcoxon)": f"{v['wilcoxon_p']:.1e}",
                                "краще": f"{v['wins']} / {v['n']}"} for k, v in p.items()]).set_index("порівняння"),
                 width="stretch")


# ---------------------------------------------------------------- чутливість

def page_sensitivity():
    header("Чутливість", "IPPO навчено з нуля 200 епізодів для кожної конфігурації; оцінка на тих самих 30 ринках")
    data = load("sensitivity_summary.json")
    if not data:
        missing("experiments/sensitivity.py")
        return
    df = pd.DataFrame(data)
    default = df[df["name"] == "default"]
    reward_part = df[df["parameter"].isin(["штраф за збій, ц", "штраф PDD, ц/с"])]
    hyper = df[~df["parameter"].isin(["штраф за збій, ц", "штраф PDD, ц/с", "базова"])]
    t1, t2 = st.tabs(["Ваги винагороди", "Гіперпараметри IPPO"])
    with t1:
        pen = pd.concat([default.assign(parameter="штраф за збій, ц", value=20.0), reward_part[reward_part["parameter"] == "штраф за збій, ц"]])
        pen = pen.sort_values("value")
        long = pd.concat([
            pd.DataFrame({"штраф за збій, ц": pen["value"], "ц/виклик": pen["ippo_reward"], "стратегія": "IPPO"}),
            pd.DataFrame({"штраф за збій, ц": pen["value"], "ц/виклик": pen["floor_reward"], "стратегія": label("lcr_asr_floor")}),
            pd.DataFrame({"штраф за збій, ц": pen["value"], "ц/виклик": pen["oracle_reward"], "стратегія": "Oracle"}),
        ]).dropna()
        st.markdown("**Результат за власними вагами кожної конфігурації**")
        show(line_chart(long, "штраф за збій, ц", "ц/виклик", "стратегія", height=300))
        view = pd.concat([default, reward_part]).assign(
            конфігурація=lambda d: d["parameter"] + " = " + d["value"].astype(str))
        view.loc[view["name"] == "default", "конфігурація"] = "базова (штраф 20 ц, PDD 1 ц/с)"
        table(view.set_index("конфігурація")[["ippo_reward", "floor_reward", "advantage_vs_floor", "profit_cents", "asr",
                                              "network_fail_rate"]].rename(columns={
            "ippo_reward": "IPPO, ц/виклик", "floor_reward": "LCR з порогом, ц/виклик", "advantage_vs_floor": "перевага IPPO",
            "profit_cents": "прибуток IPPO, ц", "asr": "ASR", "network_fail_rate": "збої мережі"}))
    with t2:
        view = pd.concat([default, hyper]).assign(конфігурація=lambda d: d["parameter"] + " = " + d["value"].astype(str))
        view.loc[view["name"] == "default", "конфігурація"] = "базова (lr 5e-4, gamma 0.9, ентропія 0.01, clip 0.2)"
        bars = view[["конфігурація", "ippo_reward"]].rename(columns={"ippo_reward": "IPPO, ц/виклик"})
        show(bar_chart(bars, "конфігурація", "IPPO, ц/виклик", highlight=[bars["конфігурація"].iloc[0]]))
        table(view.set_index("конфігурація")[["ippo_reward", "advantage_vs_floor", "asr", "network_fail_rate"]].rename(columns={
            "ippo_reward": "IPPO, ц/виклик", "advantage_vs_floor": "перевага над LCR з порогом", "asr": "ASR",
            "network_fail_rate": "збої мережі"}))


# ---------------------------------------------------------------- Парето

def page_pareto():
    header("Маржа проти якості", "прибуток на виклик і ASR на 30 ринках; обведені точки належать Парето-фронту")
    data = load("pareto.json")
    if not data:
        missing("experiments/pareto.py")
        return
    df = pd.DataFrame(data)
    df["точка"] = df["family"] + ": " + df["label"]
    mode = st.segmented_control("Фронт", ["без oracle", "з oracle"], default="без oracle", label_visibility="collapsed")
    col = "pareto_practical" if mode != "з oracle" and "pareto_practical" in df else "pareto"
    df[col] = df[col].fillna(False).astype(bool)
    front = df[df[col]].sort_values("asr")
    base = alt.Chart(df).encode(x=alt.X("asr:Q", title="ASR", scale=alt.Scale(zero=False), axis=alt.Axis(format="%")),
                                y=alt.Y("profit_cents:Q", title="прибуток, ц/виклик", scale=alt.Scale(zero=False)))
    pts = base.mark_point(size=90, filled=True, opacity=0.9).encode(
        color=alt.Color("family:N", title=None), shape=alt.Shape("family:N", title=None),
        tooltip=["точка", alt.Tooltip("asr:Q", format=".3f"), alt.Tooltip("profit_cents:Q", format=".2f"),
                 alt.Tooltip("network_fail_rate:Q", format=".3f", title="збої мережі")])
    ring = alt.Chart(front).mark_point(size=260, color="#222", strokeWidth=1.2).encode(x="asr:Q", y="profit_cents:Q")
    line = alt.Chart(front).mark_line(color="#222", strokeDash=[4, 3], strokeWidth=1).encode(x="asr:Q", y="profit_cents:Q")
    show(alt.layer(line, pts, ring).properties(height=420).configure_legend(orient="bottom").configure_view(strokeWidth=0))
    st.caption("Oracle знає приховані параметри ринку, тому фронт «без oracle» показує межу для практичних стратегій.")
    table(df.set_index("точка")[["asr", "profit_cents", "network_fail_rate", col]].rename(columns={
        "asr": "ASR", "profit_cents": "прибуток, ц/виклик", "network_fail_rate": "збої мережі", col: "на фронті"}))
