"""Юніт-тести для MultiDirectionRoutingEnv."""
import numpy as np

from env.multi_agent_env import MultiDirectionRoutingEnv


def test_reset_returns_all_agents():
    env = MultiDirectionRoutingEnv(n_directions=5, n_carriers=10, episode_length=20, seed=1)
    obs, infos = env.reset()
    assert len(env.agents) == 5
    assert set(obs.keys()) == set(env.agents)
    assert all(o.shape == (50,) for o in obs.values())


def test_step_all_agents():
    env = MultiDirectionRoutingEnv(n_directions=3, n_carriers=5, episode_length=20, seed=1)
    env.reset()
    actions = {agent: 0 for agent in env.agents}
    obs, rewards, terms, truncs, infos = env.step(actions)
    assert set(rewards.keys()) == {"direction_0", "direction_1", "direction_2"}
    assert all(isinstance(r, float) for r in rewards.values())


def test_quota_failover_triggers():
    """При малій квоті на carrier 0 очікуємо failover на інший carrier."""
    env = MultiDirectionRoutingEnv(
        n_directions=5, n_carriers=5, episode_length=20, seed=2,
        carrier_quotas={0: 1, 1: 100, 2: 100, 3: 100, 4: 100},
    )
    env.reset()
    # Всі агенти обирають carrier 0 одночасно -> квота (1) вичерпається на 1-му кроці
    all_carrier_ids_over_time = []
    for _ in range(5):
        actions = {agent: 0 for agent in env.agents}
        obs, rewards, terms, truncs, infos = env.step(actions)
        all_carrier_ids_over_time.extend(info["carrier_id"] for info in infos.values())
    # Перевіряємо що хоч раз спрацював failover (були виклики не на carrier 0)
    assert any(cid != 0 for cid in all_carrier_ids_over_time)


def test_episode_ends_and_clears_agents():
    env = MultiDirectionRoutingEnv(n_directions=3, n_carriers=5, episode_length=5, seed=3)
    env.reset()
    for i in range(5):
        actions = {agent: 0 for agent in env.agents}
        obs, rewards, terms, truncs, infos = env.step(actions)
    assert env.agents == []
