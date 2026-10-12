"""Тести операційної частини: сценарії, протокол узгодження, обмеження, план, аудит, аномалії, HITL, API."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from env.multi_agent_env import Market, MultiDirectionRoutingEnv, RouteRequest
from ops.anomaly import AnomalyDetector
from ops.cdr_metrics import RollingQualityMonitor, aggregate_cdr
from ops.constraints import CommitmentTracker, ContractConstraints, apply_constraints
from ops.economics import economic_effect
from ops.feedback import FeedbackStore
from ops.route_plan import BatchReplanner, build_entries, direction_priority
from ops.route_selector import SOURCE_POLICY, SOURCE_TIMEOUT, OnlineRouteSelector, floor_lcr_chain

MODEL = Path(__file__).parent.parent / "results" / "marl_final_agent.pt"


class UniformScorer:
    """Політика-заглушка: рівномірний розподіл (тести без torch)."""

    def __init__(self, n):
        self.n = n

    def probs(self, observations):
        return np.full((len(observations), self.n), 1.0 / self.n)


# ---------------------------------------------------------------- середовище

def test_route_request_equals_plain_action():
    """RouteRequest з одним carrier дає той самий результат, що й ціле число (поведінка за замовчуванням не змінилась)."""
    results = []
    for wrap in (False, True):
        env = MultiDirectionRoutingEnv(n_directions=4, n_carriers=6, episode_length=10, seed=3)
        env.reset(seed=3)
        total = 0.0
        for t in range(10):
            acts = {a: (RouteRequest([t % 6]) if wrap else t % 6) for a in env.agents}
            _, r, _, _, _ = env.step(acts)
            total += sum(r.values())
        results.append(total)
    assert results[0] == results[1]


def test_quality_drop_degrades_and_reset_restores():
    env = MultiDirectionRoutingEnv(n_directions=3, n_carriers=8, episode_length=20, seed=1, scenario="quality_drop")
    env.reset(seed=1)
    before = [p.base_ner for p in env.carrier_profiles]
    for _ in range(10):
        env.step({a: 0 for a in env.agents})
    degraded = env.degraded_carriers
    assert len(degraded) == 5
    for c in degraded:
        assert env.carrier_profiles[c].base_ner < before[c]
    env.reset(seed=1)
    assert [p.base_ner for p in env.carrier_profiles] == before


def test_peak_load_halves_capacity_in_window():
    env = MultiDirectionRoutingEnv(n_directions=3, n_carriers=5, episode_length=40, seed=2, scenario="peak_load")
    env.reset(seed=2)
    base = [p.capacity for p in env.carrier_profiles]
    for t in range(1, 41):
        env.step({a: 0 for a in env.agents})
        caps = [p.capacity for p in env.carrier_profiles]
        if 10 <= t < 30:
            assert caps == [max(1, int(c * 0.5)) for c in base]
        else:
            assert caps == base


def test_arbiter_serves_higher_bid_first():
    """Квота 1 на carrier 0: з координатором пулу його отримує запит з більшою ставкою."""
    wins = 0
    for seed in range(20):
        env = MultiDirectionRoutingEnv(n_directions=2, n_carriers=3, episode_length=5, seed=seed,
                                       carrier_quotas={0: 1, 1: 100, 2: 100}, coordination="arbiter")
        env.reset(seed=seed)
        env._shared_load[:] = 0
        env._carrier_quotas = {0: 1, 1: 100, 2: 100}
        _, _, _, _, infos = env.step({"direction_0": RouteRequest([0, 2], bid=0.1),
                                      "direction_1": RouteRequest([0, 2], bid=0.9)})
        # якщо перший виклик на carrier 0 не відповів, канал не зайнятий і другий теж його отримує
        if infos["direction_1"]["carrier_id"] == 0 and not infos["direction_1"]["failover"]:
            wins += 1
        if infos["direction_1"]["call_succeeded"]:
            assert infos["direction_0"]["carrier_id"] == 2      # резерв з власного ланцюжка, не найдешевший
    assert wins == 20


def test_custom_market_option():
    env = MultiDirectionRoutingEnv(n_directions=2, n_carriers=4, episode_length=5, seed=0)
    env.reset(seed=0)
    profiles = [p for p in env.carrier_profiles]
    market = Market(profiles, [0.5, 0.6], [0.6, 0.7])
    env.reset(seed=11, options={"market": market})
    assert env.retail_rates == {"direction_0": 0.5, "direction_1": 0.6}


# ---------------------------------------------------------------- метрики CDR

def test_aggregate_cdr_definitions():
    cdr = pd.DataFrame({"carrier_id": [1, 1, 1, 1], "outcome": ["answered", "no_answer", "network_fail", "answered"],
                        "acd_sec": [120, 0, 0, 60], "pdd_ms": [2000, 2500, 3000, 1500]})
    row = aggregate_cdr(cdr).loc[1]
    assert row["ASR"] == pytest.approx(0.5)
    assert row["NER"] == pytest.approx(0.75)
    assert row["ACD, с"] == pytest.approx(90)
    assert row["хвилини"] == pytest.approx(3.0)


def test_rolling_monitor_window():
    m = RollingQualityMonitor(n_carriers=2, window=3)
    for outcome in ["network_fail", "network_fail", "answered", "answered", "answered"]:
        m.update(0, outcome, 60, 2000)
    snap = m.snapshot()
    assert snap.loc[0, "спроби у вікні"] == 3 and snap.loc[0, "ASR"] == pytest.approx(1.0)
    assert np.isnan(snap.loc[1, "ASR"])


# ---------------------------------------------------------------- обмеження

def test_constraints_block_floor_pin():
    probs = np.array([0.7, 0.2, 0.1])
    asr = np.array([0.6, 0.4, 0.6])
    c = ContractConstraints(asr_floor=0.5, blocked={("d", 0)})
    p = apply_constraints(probs, asr, "d", c)
    assert p[0] == 0 and p[1] == 0 and p[2] == pytest.approx(1.0)
    c.pinned = {"d": 1}
    assert apply_constraints(probs, asr, "d", c)[1] == 1.0


def test_commitment_reaches_target():
    """Зобов'язання 10% на carrier, якого політика не обирає: фактична частка наближається до цілі."""
    rng = np.random.default_rng(0)
    probs = np.array([0.98, 0.01, 0.01])
    c = ContractConstraints(commitments={2: 0.10})
    tracker = CommitmentTracker(3)
    for _ in range(3000):
        p = apply_constraints(probs, np.ones(3), "d", c, tracker)
        tracker.record(int(rng.choice(3, p=p)))
    assert tracker.fulfilment({2: 0.10})[2] > 0.9


# ---------------------------------------------------------------- селектор і план

def _obs(env):
    obs, _ = env.reset(seed=4)
    return obs


def test_selector_chain_and_timeout_fallback():
    env = MultiDirectionRoutingEnv(n_directions=3, n_carriers=6, episode_length=5, seed=4)
    obs = _obs(env)
    sel = OnlineRouteSelector(UniformScorer(6), 6, budget_ms=1e6, chain_length=3)
    d = sel.decide(obs)
    assert all(len(set(x.chain)) == 3 and x.source == SOURCE_POLICY for x in d.values())
    slow = OnlineRouteSelector(UniformScorer(6), 6, budget_ms=1.0, simulated_delay_ms=5)
    d = slow.decide(obs)
    assert all(x.source == SOURCE_TIMEOUT for x in d.values())
    assert d["direction_0"].chain == floor_lcr_chain(obs["direction_0"], 6)


def test_plan_exports_and_priority():
    env = MultiDirectionRoutingEnv(n_directions=4, n_carriers=6, episode_length=5, seed=4)
    obs = _obs(env)
    prices = np.array([p.base_price for p in env.carrier_profiles])
    rp = BatchReplanner(UniformScorer(6), prices, "test", interval_steps=5, max_directions=2)
    plan = rp.replan(0, obs)
    assert len(plan.chains()) == 4
    assert plan.to_kamailio_dr_rules().count("\n") == 5           # заголовок + 4 правила
    assert "prefix;direction_name;priority" in plan.to_csv()
    entries = build_entries("direction_0", np.array([.5, .3, .1, .05, .03, .02]), obs["direction_0"], prices, 3)
    assert [e.priority for e in entries] == [1, 2, 3] and sum(e.share for e in entries) == pytest.approx(1.0)
    prio = direction_priority({"a": 10, "b": 10}, {"a": [0.5, 0.5, 0.5], "b": [0.2, 0.8, 0.5]})
    assert prio["b"] > prio["a"]                                    # нестабільний напрямок важливіший
    plan2 = rp.replan(5, obs)
    assert plan2.version == 2 and len(plan2.recomputed) == 2


# ---------------------------------------------------------------- аудит

@pytest.mark.skipif(not MODEL.exists(), reason="немає навченої моделі")
def test_audit_replay_reproduces_decisions(tmp_path):
    from agents.ippo import IPPOAgent
    from ops.audit import AuditLog, replay_check
    from ops.route_selector import IPPOScorer
    agent = IPPOAgent.from_checkpoint(MODEL)
    n_dir, n_car = agent.actor.agent_embedding.in_features, agent.actor.n_carriers
    env = MultiDirectionRoutingEnv(n_directions=n_dir, n_carriers=n_car, episode_length=5, seed=9)
    obs, _ = env.reset(seed=9)
    scorer = IPPOScorer(agent, env.possible_agents)
    log = AuditLog(tmp_path / "audit.jsonl", "v", 9)
    decisions = OnlineRouteSelector(scorer, n_car, budget_ms=1e6).decide(obs)
    ids = {a: log.log_decision(0, d, obs[a]) for a, d in decisions.items()}
    _, rewards, _, _, infos = env.step(OnlineRouteSelector.to_actions(decisions))
    for a in ids:
        log.log_outcome(ids[a], infos[a], rewards[a])
    records = AuditLog.load(tmp_path / "audit.jsonl")
    assert len(records) == n_dir and all(replay_check(r, scorer) for r in records)
    records[0]["policy_probs"][0] += 0.5                              # підроблений запис не проходить перевірку
    assert not replay_check(records[0], scorer)


# ---------------------------------------------------------------- аномалії

def _infos(carrier, fail_p, rng, pdd=2000):
    return {"d": {"carrier_id": carrier, "network_fail": rng.random() < fail_p, "pdd": pdd,
                  "call_succeeded": False, "outcome": "x"}}


def test_anomaly_detects_failure_jump_without_false_alarms():
    rng = np.random.default_rng(0)
    det = AnomalyDetector(n_carriers=2)
    for t in range(600):
        det.update(t, _infos(0, 0.10, rng))
    assert not [a for a in det.alerts if a.kind == "ner_drop"]
    for t in range(600, 700):
        det.update(t, _infos(0, 0.45, rng))
    assert any(a.kind == "ner_drop" and a.entity == "carrier 0" for a in det.alerts)


def test_measured_ner_drop_detected():
    det = AnomalyDetector(n_carriers=3)
    rng = np.random.default_rng(1)
    for t in range(50):
        det.update_measured(t, 0.88 + rng.normal(0, 0.005, 3))
    assert not det.alerts
    alerts = det.update_measured(50, np.array([0.88, 0.60, 0.88]))
    assert [a.entity for a in alerts] == ["carrier 1"]


# ---------------------------------------------------------------- HITL і економіка

def test_feedback_reconstructs_constraints():
    store = FeedbackStore()
    store.add("block", "direction_1", 3)
    store.add("block", "direction_1", 4)
    store.add("unblock", "direction_1", 3)
    store.add("pin", "direction_2", 7)
    store.add("accept", "direction_2")
    store.add("reject", "direction_2")
    c = store.apply_to(ContractConstraints())
    assert c.blocked == {("direction_1", 4)} and c.pinned == {"direction_2": 7}
    assert store.acceptance_rate() == pytest.approx(0.5)
    with pytest.raises(ValueError):
        store.add("delete_everything", "direction_1")


def test_economic_effect_formula():
    e = economic_effect(2.0, (1.0, 3.0), attempts_per_day=10_000, implementation_eur=12_000, monthly_opex_eur=1_000,
                        baseline_cents=5.0)
    assert e.monthly_gain_eur == pytest.approx(0.02 * 10_000 * 30 - 1_000)
    assert e.payback_months == pytest.approx(12_000 / 5_000)
    assert e.relative_uplift == pytest.approx(0.4)


# ---------------------------------------------------------------- дообучення і API

@pytest.mark.skipif(not MODEL.exists(), reason="немає навченої моделі")
def test_incremental_update_and_rollback():
    from agents.ippo import IPPOAgent
    from ops.online_update import IncrementalUpdater
    agent = IPPOAgent.from_checkpoint(MODEL)
    n_dir, obs_dim = agent.actor.agent_embedding.in_features, agent.actor.n_carriers * 5 + agent.actor.agent_embedding.in_features
    rng = np.random.default_rng(0)
    upd = IncrementalUpdater(agent, n_dir, update_every=5, max_kl=-1.0)    # будь-яке оновлення -> відкат
    before = {k: v.clone() for k, v in agent.actor.state_dict().items()}
    for _ in range(5):
        obs = rng.random((n_dir, obs_dim)).astype(np.float32)
        upd.record(obs, rng.integers(0, agent.actor.n_carriers, n_dir), rng.normal(5, 2, n_dir).astype(np.float32), obs)
    assert upd.history and upd.history[0]["rolled_back"]
    assert all((before[k] == v).all() for k, v in agent.actor.state_dict().items())


@pytest.mark.skipif(not MODEL.exists(), reason="немає навченої моделі")
def test_api_endpoints():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from service.api import app
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.post("/simulate?steps=5").json()["step"] == 5
        rec = client.get("/route/direction_0").json()
        assert len(rec["chain"]) == 3
        top = rec["chain"][0]["carrier_id"]
        client.post("/feedback", json={"action": "block", "direction": "direction_0", "carrier": top})
        assert client.get("/route/direction_0").json()["chain"][0]["carrier_id"] != top
        assert client.get("/plan?fmt=kamailio").text.startswith("ruleid")
        assert client.get("/route/unknown").status_code == 404
        assert client.post("/feedback", json={"action": "bad", "direction": "direction_0"}).status_code == 422
