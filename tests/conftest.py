from pathlib import Path

import numpy as np
import pytest
import torch

EXAMPLES = Path(__file__).resolve().parents[1] / 'multi-agent-emergence-environments' / 'examples'

# (environment jsonnet, policy npz) pairs shipped with the paper
POLICY_PAIRS = [
    ('hide_and_seek_quadrant', 'hide_and_seek_quadrant'),
    ('hide_and_seek_quadrant', 'hide_and_seek_quadrant_physics_exploits'),
    ('hide_and_seek_full', 'hide_and_seek_full'),
    *[('hide_and_seek_full', f'hide_and_seek_policy_phases/{p}')
      for p in ('a_chasing', 'b_forts', 'c_ramps', 'd_ramp_defense', 'e_box_surfing')],
    ('blueprint', 'blueprint'),
    ('lock_and_return', 'lock_and_return'),
    ('sequential_lock', 'sequential_lock'),
    ('shelter', 'shelter'),
]
ENVS = sorted({env for env, _ in POLICY_PAIRS})


def make_env(name):
    from mujoco_worldgen.util.envs.flexible_load import load_env
    from mujoco_worldgen.gym_compat.spaces import Tuple
    from mae_envs.wrappers.multi_agent import JoinMultiAgentActions
    env = load_env(str(EXAMPLES / f'{name}.jsonnet'))
    if isinstance(env.action_space, Tuple):
        env = JoinMultiAgentActions(env)
    return env


def random_action(env):
    return {k: np.array(s.sample()) for k, s in env.action_space.spaces.items()}


@pytest.fixture(autouse=True, scope='session')
def _single_thread_torch():
    torch.set_num_threads(1)
