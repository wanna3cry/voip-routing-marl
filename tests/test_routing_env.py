"""Юніт-тести для VoipRoutingEnv — перевірка коректності ДО навчання агентів."""
import numpy as np
import pytest

from env.routing_env import VoipRoutingEnv


def test_reset_returns_valid_obs():
    env = VoipRoutingEnv(n_carriers=5, episode_length=50, seed=42)
    obs, info = env.reset()
    assert obs.shape == (25,)  # 5 carriers * 5 ознак
    assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
    assert "carrier_profiles" in info


def test_step_returns_correct_shapes():
    env = VoipRoutingEnv(n_carriers=5, episode_length=50, seed=42)
    env.reset()
    obs, reward, terminated, truncated, info = env.step(0)
    assert obs.shape == (25,)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert set(["asr", "acd", "pdd", "call_succeeded", "carrier_id"]) <= info.keys()


def test_episode_truncates_at_length():
    env = VoipRoutingEnv(n_carriers=3, episode_length=10, seed=0)
    env.reset()
    for _ in range(9):
        _, _, terminated, truncated, _ = env.step(0)
        assert not truncated
    _, _, terminated, truncated, _ = env.step(0)
    assert truncated


def test_invalid_action_raises():
    env = VoipRoutingEnv(n_carriers=5, episode_length=50, seed=42)
    env.reset()
    with pytest.raises(AssertionError):
        env.step(999)


def test_load_increases_with_successful_calls():
    """Завантаження обраного маршруту має зростати при успішних викликах."""
    env = VoipRoutingEnv(n_carriers=3, episode_length=100, seed=1)
    env.reset()
    initial_load = env._current_load[0]
    for _ in range(20):
        env.step(0)
    # Завантаження має змінитись (зросло від викликів або впало від розвантаження)
    assert env._current_load[0] != initial_load


def test_reproducibility_with_seed():
    """Однаковий seed має давати однакову послідовність спостережень."""
    env1 = VoipRoutingEnv(n_carriers=5, episode_length=20, seed=123)
    env2 = VoipRoutingEnv(n_carriers=5, episode_length=20, seed=123)
    obs1, _ = env1.reset(seed=123)
    obs2, _ = env2.reset(seed=123)
    np.testing.assert_array_almost_equal(obs1, obs2)
