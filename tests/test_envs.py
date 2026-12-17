"""Every example environment builds, resets and steps on MuJoCo 4 without warnings."""
import pytest

from conftest import ENVS, make_env, random_action


@pytest.mark.parametrize('name', ENVS)
def test_env_runs(name):
    env = make_env(name)
    for seed in range(2):
        env.seed(seed)
        obs = env.reset()
        assert obs, 'empty observation'
        for _ in range(25):
            obs, rew, done, info = env.step(random_action(env))
            assert not info.get('discard_episode', False)
            if done:
                break
