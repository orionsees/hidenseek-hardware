"""Pretrained policies load into the PyTorch port and play well."""
import numpy as np
import pytest

from conftest import EXAMPLES, POLICY_PAIRS, make_env, random_action
from ma_policy.load_policy import load_policy


@pytest.mark.parametrize('env_name,policy_name', POLICY_PAIRS,
                         ids=[p.split('/')[-1] for _, p in POLICY_PAIRS])
def test_policy_loads_and_acts(env_name, policy_name):
    env = make_env(env_name)
    obs = env.reset()
    policy = load_policy(str(EXAMPLES / f'{policy_name}.npz'), env=env)  # strict: no missing/unused weights
    for _ in range(5):
        action, info = policy.act(obs)
        assert set(action) == set(env.action_space.spaces)
        assert np.all(np.isfinite(info['vpred']))
        obs, *_ = env.step(action)


def _returns(env, act, episodes):
    out = []
    for seed in range(episodes):
        env.seed(seed)
        obs, done, total = env.reset(), False, 0
        while not done:
            obs, rew, done, _ = env.step(act(obs))
            total = total + rew
        out.append(total)
    return np.array(out)


@pytest.mark.slow
def test_quadrant_policy_beats_random_and_matches_value_head():
    env = make_env('hide_and_seek_quadrant')
    env.reset()
    policy = load_policy(str(EXAMPLES / 'hide_and_seek_quadrant.npz'), env=env)
    episodes = 10
    policy_returns, predicted = [], []
    for seed in range(episodes):
        env.seed(seed)
        obs, done, total = env.reset(), False, 0
        policy.reset()
        action, info = policy.act(obs)
        predicted.append(info['vpred'])
        while not done:
            obs, rew, done, _ = env.step(action)
            total = total + rew
            if not done:
                action, _ = policy.act(obs)
        policy_returns.append(total)
    hider_return = np.mean(policy_returns, 0)[0]
    hider_predicted = np.mean(predicted, 0)[0]
    hider_random = _returns(env, lambda obs: random_action(env), episodes).mean(0)[0]

    # Measured with the verified port: return ~ +40, value head ~ +38, random ~ -10.
    # Porting bugs (wrong LSTM gate order, flipped conv, swapped q/k, no obs normalization)
    # drop the return to between -10 and +4.
    assert hider_return > 25
    assert hider_return > hider_random + 25
    assert abs(hider_return - hider_predicted) < 20
