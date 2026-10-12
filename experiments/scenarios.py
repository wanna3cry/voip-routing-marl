"""
Сценарії тестування і перевірка операційних механізмів (п.3.1 плану; також п.1.5, 2.2, 2.3, 2.6, 4.6).

Сценарії (env/multi_agent_env.py): stationary, quality_drop (з кроку 100 п'ять найпривабливіших
carriers втрачають 0.2 NER і +1.5 с PDD), peak_load (кроки 50-149: ємність пулу вдвічі менша).
Політики на тих самих 30 ринках (seeds 1000..1029):
- евристики: LCR, LCR з порогом ASR, QBR, oracle (привілейований орієнтир);
- IPPO як є (навчена модель, без змін);
- IPPO + ланцюжки резервних маршрутів (failover по ланцюжку агента, п.2.3);
- IPPO + ланцюжки + координатор пулу (аукціон за ємність, п.1.5);
- LCR з порогом + ланцюжки (та сама механіка для евристики);
- IPPO + інкрементальне дообучення під час роботи (п.2.2);
- IPPO + договірні обмеження: поріг ASR 50% і зобов'язання 5% трафіку на два carriers (п.2.6).
Для IPPO також працює детектор аномалій (п.4.6): у quality_drop рахуємо, чи і як швидко
виявлено деградовані carriers; у stationary — хибні сповіщення.

Вихід: results/scenarios.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from scipy import stats

from agents.baseline_lcr import BaselineLCRAgent, MyopicOracleAgent, QualityBasedRoutingAgent, QualityFloorLCRAgent
from agents.ippo import IPPOAgent
from env.multi_agent_env import SCENARIOS, MultiDirectionRoutingEnv, RouteRequest
from experiments.ippo_training import evaluate_detailed, ippo_act_fn, obs_batch
from experiments.marl_common import EPISODE_LENGTH, N_CARRIERS, N_DIRECTIONS, RESULTS_DIR, SEED
from ops.anomaly import AnomalyDetector
from ops.constraints import CommitmentTracker, ContractConstraints
from ops.online_update import IncrementalUpdater
from ops.route_selector import IPPOScorer, OnlineRouteSelector, floor_lcr_chain

MODEL = RESULTS_DIR / "marl_final_agent.pt"
COMMIT_SHARE = 0.05
COMMIT_PRICE_RANKS = (12, 18)     # зобов'язання на carriers із середньою і високою ціною


def make_env(scenario: str, coordination: str = "none") -> MultiDirectionRoutingEnv:
    return MultiDirectionRoutingEnv(n_directions=N_DIRECTIONS, n_carriers=N_CARRIERS, episode_length=EPISODE_LENGTH,
                                    seed=SEED, scenario=scenario, coordination=coordination)


class StepRecorder:
    """Середня винагорода по кроках епізоду (для графіків сценаріїв)."""

    def __init__(self):
        self.sum = np.zeros(EPISODE_LENGTH)
        self.n = np.zeros(EPISODE_LENGTH)
        self.t = 0

    def reset(self):
        self.t = 0

    def __call__(self, rewards: dict, infos: dict):
        self.sum[self.t] += float(np.mean(list(rewards.values())))
        self.n[self.t] += 1
        self.t += 1

    def curve(self) -> list[float]:
        return (self.sum / np.maximum(self.n, 1)).round(4).tolist()


def run_policy(scenario: str, name: str, agent_factory) -> dict:
    """agent_factory(env) -> (act_fn, on_reset, on_step, extra) ; повертає метрики + криву по кроках."""
    coordination = "arbiter" if name.endswith("arbiter") else "none"
    env = make_env(scenario, coordination)
    act_fn, on_reset, on_step, extra = agent_factory(env)
    rec = StepRecorder()

    def _reset():
        rec.reset()
        if on_reset:
            on_reset()

    def _step(r, i):
        rec(r, i)
        if on_step:
            on_step(r, i)

    started = time.time()
    result = evaluate_detailed(env, act_fn, on_reset=_reset, on_step=_step)
    result["step_curve"] = rec.curve()
    result.update(extra() if callable(extra) else {})
    print(f"  {scenario:12s} {name:22s} {result['mean_step_reward']:6.2f} ц/виклик  ASR {result['asr']:.3f}  "
          f"failover {result['failover_rate']:.3f}  ({time.time() - started:.0f}s)", flush=True)
    return result


# ---------------------------------------------------------------- фабрики політик

def heuristic(cls):
    def factory(env):
        policy = cls(env)
        return (lambda obs: {a: policy.act(o) for a, o in obs.items()}), policy.reset, None, None
    return factory


def oracle(env):
    oracles = {a: MyopicOracleAgent(env, a) for a in env.possible_agents}
    return (lambda obs: {a: oracles[a].act(o) for a, o in obs.items()}), None, None, None


def floor_chain(env):
    return (lambda obs: {a: RouteRequest(floor_lcr_chain(o, env.n_carriers)) for a, o in obs.items()}), None, None, None


def ippo_plain(agent):
    def factory(env):
        return ippo_act_fn(agent, env), None, None, None
    return factory


def with_detector(factory):
    """Додає до будь-якої політики детектор аномалій (п.4.6), що спостерігає її трафік."""
    def wrapped(env):
        act, inner_reset, inner_step, inner_extra = factory(env)
        state = {"det": None, "t": 0, "found": [], "false": 0, "calls": 0, "dir_alerts": 0, "after": None}

        def on_reset():
            if inner_reset:
                inner_reset()
            state["det"], state["t"] = AnomalyDetector(env.n_carriers), 0
            state["after"] = np.zeros(env.n_carriers)

        def on_step(rewards, infos):
            if inner_step:
                inner_step(rewards, infos)
            state["t"] += 1
            load = env.shared_load / np.array([p.capacity for p in env.carrier_profiles])
            state["det"].update(state["t"], infos, load)
            state["det"].update_measured(state["t"], np.array([env._last_metrics[i][0] for i in range(env.n_carriers)]))
            state["calls"] += len(infos)
            if state["t"] > EPISODE_LENGTH // 2:
                for info in infos.values():
                    state["after"][info["carrier_id"]] += 1
            if state["t"] == EPISODE_LENGTH:      # кінець епізоду: оцінюємо, поки ринок ще цей
                _score_detector(state, env)

        def extra():
            base = inner_extra() if callable(inner_extra) else {}
            return {**base, "detector": _detector_summary(state)}
        return act, on_reset, on_step, extra
    return wrapped


def _score_detector(state: dict, env):
    """
    Підсумок епізоду. Деградований carrier можна виявити лише за трафіком через нього,
    тому recall рахуємо і серед усіх деградованих, і серед тих, що після деградації
    отримали щонайменше 30 спроб.
    """
    degraded = set(env.degraded_carriers)
    onset = EPISODE_LENGTH // 2
    first = {}
    for a in state["det"].alerts:
        if a.kind == "asr_drop":
            state["dir_alerts"] += 1
        if a.kind in ("ner_drop", "pdd_spike") and a.entity.startswith("carrier"):
            c = int(a.entity.split()[1])
            if c in degraded and a.step >= onset:
                first.setdefault(c, a.step - onset)
            elif c not in degraded:
                state["false"] += 1
    used = {c for c in degraded if state["after"][c] >= 30}
    state["found"].append({"degraded": len(degraded), "detected": len(first), "used": len(used),
                           "detected_used": len(used & set(first)), "delays": list(first.values())})


def _detector_summary(state: dict) -> dict:
    eps = state["found"]
    tot = lambda k: sum(e[k] for e in eps)
    delays = [d for e in eps for d in e["delays"]]
    return {"degraded_total": tot("degraded"), "detected_total": tot("detected"),
            "recall": tot("detected") / tot("degraded") if tot("degraded") else None,
            "used_degraded_total": tot("used"),
            "recall_used": tot("detected_used") / tot("used") if tot("used") else None,
            "median_delay_steps": float(np.median(delays)) if delays else None,
            "false_carrier_alerts_per_1000_calls": 1000 * state["false"] / max(state["calls"], 1),
            "direction_alerts_per_1000_calls": 1000 * state["dir_alerts"] / max(state["calls"], 1)}


def ippo_selector(agent, constrained: bool = False):
    def factory(env):
        selector = OnlineRouteSelector(IPPOScorer(agent, env.possible_agents), env.n_carriers,
                                       budget_ms=1e9, seed=SEED)
        fulfil = []

        def on_reset():
            if constrained:
                if selector.constraints is not None and selector.tracker.total:
                    fulfil.append(list(selector.tracker.fulfilment(selector.constraints.commitments).values()))
                ranks = np.argsort(env._prices)
                selector.constraints = ContractConstraints(
                    asr_floor=0.50, commitments={int(ranks[r]): COMMIT_SHARE for r in COMMIT_PRICE_RANKS})
            selector.tracker = CommitmentTracker(env.n_carriers)

        def extra():
            if not constrained:
                return {}
            fulfil.append(list(selector.tracker.fulfilment(selector.constraints.commitments).values()))
            flat = np.array([f for ep in fulfil for f in ep])
            return {"commitment_fulfilment_mean": float(flat.mean()), "commitments_met_share": float((flat >= 0.95).mean())}

        act = lambda obs: selector.to_actions(selector.decide(obs))
        return act, on_reset, (lambda r, i: selector.record(i)), extra
    return factory


def ippo_online(model_path: Path):
    """Окрема копія моделі, яка донавчається під час роботи на всіх 30 ринках поспіль (неперервне навчання)."""
    def factory(env):
        agent = IPPOAgent.from_checkpoint(model_path)
        updater = IncrementalUpdater(agent, env.n_directions)
        index = {a: i for i, a in enumerate(env.possible_agents)}
        agents = list(env.possible_agents)
        state = {"pending": None}   # перехід (s, a, r) чекає на s' — наступне спостереження

        def act(observations):
            batch = obs_batch(observations, agents, index, env.n_directions)
            if state["pending"] is not None:
                prev, used, rewards = state["pending"]
                updater.record(prev, used, rewards, batch)
            actions, _, _ = agent.act_batch(batch)
            state["pending"], state["obs"] = None, batch
            return {a: int(x) for a, x in zip(agents, actions)}

        def on_reset():
            # вікно дообучення не переходить через межу ринків
            state["pending"] = None
            updater.buffer.clear()

        def on_step(rewards, infos):
            used = np.array([infos[a]["carrier_id"] for a in agents])
            state["pending"] = (state["obs"], used, np.array([rewards[a] for a in agents], dtype=np.float32))

        def extra():
            h = updater.history
            return {"online_updates": len(h), "online_rollbacks": int(sum(x["rolled_back"] for x in h))}
        return act, on_reset, on_step, extra
    return factory


def paired(a: list[float], b: list[float]) -> dict:
    d = np.asarray(a) - np.asarray(b)
    se = d.std(ddof=1) / np.sqrt(len(d))
    t = stats.t.ppf(0.975, len(d) - 1)
    return {"mean_diff": float(d.mean()), "ci95": [float(d.mean() - t * se), float(d.mean() + t * se)],
            "wilcoxon_p": float(stats.wilcoxon(a, b).pvalue), "wins": int((d > 0).sum())}


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    agent = IPPOAgent.from_checkpoint(MODEL)
    out = {}
    for scenario in SCENARIOS:
        policies = {
            "baseline_lcr": heuristic(BaselineLCRAgent),
            "lcr_asr_floor": with_detector(heuristic(QualityFloorLCRAgent)),
            "lcr_asr_floor_chain": floor_chain,
            "qbr": heuristic(QualityBasedRoutingAgent),
            "myopic_oracle": oracle,
            "ippo": with_detector(ippo_plain(agent)),
            "ippo_chain": ippo_selector(agent),
            "ippo_chain_arbiter": ippo_selector(agent),
            "ippo_online": ippo_online(MODEL),
            "ippo_constrained": ippo_selector(agent, constrained=True),
        }
        out[scenario] = {name: run_policy(scenario, name, f) for name, f in policies.items()}
        res = out[scenario]
        out[scenario]["_paired"] = {
            f"{a}_vs_{b}": paired(res[a]["episode_means"], res[b]["episode_means"])
            for a, b in (("ippo", "lcr_asr_floor"), ("ippo_chain", "ippo"), ("ippo_chain_arbiter", "ippo"),
                         ("ippo_online", "ippo"), ("ippo_constrained", "ippo"),
                         ("lcr_asr_floor_chain", "lcr_asr_floor"), ("ippo", "myopic_oracle"))
        }
        for k, v in out[scenario]["_paired"].items():
            print(f"    {k:34s} Δ={v['mean_diff']:+.2f} [{v['ci95'][0]:+.2f}; {v['ci95'][1]:+.2f}] "
                  f"p={v['wilcoxon_p']:.1e}", flush=True)
        (RESULTS_DIR / "scenarios.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Збережено: {RESULTS_DIR / 'scenarios.json'}")


if __name__ == "__main__":
    main()
