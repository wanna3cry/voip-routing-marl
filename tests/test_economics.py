"""Тести економіки моделі: маржа, результати виклику, тарифи напрямків, failover, ціна-якість."""
import numpy as np

from agents.baseline_lcr import QualityFloorLCRAgent
from agents.reward import (
    OUTCOME_ANSWERED, OUTCOME_NETWORK_FAIL, OUTCOME_NO_ANSWER,
    RewardWeights, compute_reward, draw_outcome, expected_reward,
)
from env.metrics import generate_carrier_profiles
from env.multi_agent_env import MultiDirectionRoutingEnv
from env.routing_env import VoipRoutingEnv


def test_cheaper_carrier_gives_higher_profit():
    """Маржа = тариф - ціна carrier: дешевший carrier при тій самій якості вигідніший."""
    w = RewardWeights()
    cheap = compute_reward(0.10 - 0.05, 180, 2000, OUTCOME_ANSWERED, w)
    expensive = compute_reward(0.10 - 0.09, 180, 2000, OUTCOME_ANSWERED, w)
    assert cheap > expensive


def test_negative_margin_is_a_loss():
    assert compute_reward(-0.02, 180, 2000, OUTCOME_ANSWERED, RewardWeights()) < 0


def test_outcome_rewards():
    w = RewardWeights()
    assert compute_reward(0.05, 180, 2000, OUTCOME_NO_ANSWER, w) == 0.0
    assert compute_reward(0.05, 180, 2000, OUTCOME_NETWORK_FAIL, w) == -w.network_fail_penalty


def test_expected_reward_increases_with_ner():
    w = RewardWeights()
    assert expected_reward(0.03, 0.95, 0.65, 180, 2000, w) > expected_reward(0.03, 0.70, 0.65, 180, 2000, w)


def test_outcome_frequencies_match_ner_and_answer_rate():
    """ASR = NER * P(відповідь); частка збоїв мережі = 1 - NER."""
    rng = np.random.default_rng(0)
    outcomes = [draw_outcome(0.85, 0.65, rng) for _ in range(40_000)]
    asr = np.mean([o == OUTCOME_ANSWERED for o in outcomes])
    fail = np.mean([o == OUTCOME_NETWORK_FAIL for o in outcomes])
    assert abs(asr - 0.85 * 0.65) < 0.01 and abs(fail - 0.15) < 0.01


def test_price_quality_positively_correlated():
    """Premium-маршрути дорожчі: кореляція ціна-NER по великому пулу додатна."""
    profiles = generate_carrier_profiles(2000, np.random.default_rng(0))
    assert np.corrcoef([p.base_price for p in profiles], [p.base_ner for p in profiles])[0, 1] > 0.3


def test_asr_in_industry_range():
    """Середній ASR у симуляторі має бути в галузевому діапазоні 45-65%."""
    env = VoipRoutingEnv(n_carriers=25, episode_length=5, seed=0)
    asr = []
    for s in range(100):
        obs, _ = env.reset(seed=s)
        asr.extend(obs.reshape(25, 5)[:, 1])
    assert 0.45 < np.mean(asr) < 0.65


def test_retail_rate_fixed_within_episode():
    env = VoipRoutingEnv(n_carriers=5, episode_length=20, seed=1)
    env.reset(seed=1)
    retail = env.retail_rate
    for a in range(5):
        _, _, _, _, info = env.step(a)
        assert np.isclose(info["margin_eur_per_min"], retail - env.carrier_profiles[a].base_price)


def test_directions_have_individual_rates_but_shared_pool_state():
    env = MultiDirectionRoutingEnv(n_directions=6, n_carriers=8, episode_length=10, seed=3)
    obs, infos = env.reset(seed=3)
    assert len({infos[a]["retail_rate"] for a in env.agents}) > 1
    o0, o1 = obs["direction_0"].reshape(8, 5), obs["direction_1"].reshape(8, 5)
    # ACD, PDD і завантаження спільні; ціна відносно тарифу і ASR — персональні
    np.testing.assert_array_equal(o0[:, 2:], o1[:, 2:])
    assert not np.allclose(o0[:, 0], o1[:, 0])


def test_failover_goes_to_cheapest_free_carrier():
    env = MultiDirectionRoutingEnv(
        n_directions=3, n_carriers=4, episode_length=10, seed=5,
        carrier_quotas={0: 0, 1: 100, 2: 100, 3: 100},
    )
    env.reset()
    _, _, _, _, infos = env.step({a: 0 for a in env.agents})
    cheapest_free = min(range(1, 4), key=lambda i: env.carrier_profiles[i].base_price)
    for info in infos.values():
        assert info["failover"] and info["carrier_id"] == cheapest_free


def test_quality_floor_lcr_respects_threshold():
    env = VoipRoutingEnv(n_carriers=4, episode_length=5, seed=0)
    agent = QualityFloorLCRAgent(env, asr_floor=0.55)
    # carrier 0 найдешевший, але з низьким ASR; carrier 2 дешевший за 1 і 3 серед якісних
    obs = np.array([[0.1, 0.40, .3, .3, 0], [0.4, 0.60, .3, .3, 0],
                    [0.3, 0.58, .3, .3, 0], [0.2, 0.50, .3, .3, 0]], dtype=np.float32).flatten()
    assert agent.act(obs) == 2
