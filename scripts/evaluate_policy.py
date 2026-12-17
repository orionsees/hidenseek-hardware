#!/usr/bin/env python
"""Headless check of a pretrained policy: its value-head prediction vs the return it actually
gets, vs random actions.

    uv run scripts/evaluate_policy.py hide_and_seek_quadrant hide_and_seek_quadrant --episodes 20
    uv run scripts/evaluate_policy.py hide_and_seek_full hide_and_seek_policy_phases/c_ramps

Names are relative to multi-agent-emergence-environments/examples/ (extensions optional).
A working port gets a return close to the value head's prediction and well above random.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from mujoco_worldgen.util.envs.flexible_load import load_env
from mujoco_worldgen.gym_compat.spaces import Tuple
from mae_envs.wrappers.multi_agent import JoinMultiAgentActions
from ma_policy.load_policy import load_policy

EXAMPLES = Path(__file__).resolve().parents[1] / 'multi-agent-emergence-environments' / 'examples'


def resolve(name, ext):
    path = Path(name)
    if not path.suffix:
        path = path.with_suffix(ext)
    return path if path.exists() else EXAMPLES / path


def episode(env, policy, seed):
    env.seed(seed)
    obs, done, total, first_value, discarded = env.reset(), False, 0, None, False
    if policy is not None:
        policy.reset()
    while not done:
        if policy is not None:
            action, info = policy.act(obs)
            if first_value is None:
                first_value = info['vpred']
        else:
            action = {k: np.array(s.sample()) for k, s in env.action_space.spaces.items()}
        obs, rew, done, info = env.step(action)
        total = total + rew
        discarded |= bool(info.get('discard_episode', False))
    return total, first_value, discarded


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('env')
    parser.add_argument('policy')
    parser.add_argument('--episodes', type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(1)

    env = load_env(str(resolve(args.env, '.jsonnet')))
    if isinstance(env.action_space, Tuple):
        env = JoinMultiAgentActions(env)
    env.reset()
    policy = load_policy(str(resolve(args.policy, '.npz')), env=env)

    start = time.time()
    played = [episode(env, policy, s) for s in range(args.episodes)]
    random = np.array([episode(env, None, s)[0] for s in range(args.episodes)])
    returns = np.array([r for r, _, _ in played])
    values = np.array([v for _, v, _ in played])
    print(f'{args.policy} on {args.env}: {args.episodes} episodes in {time.time() - start:.0f}s, '
          f'discarded {sum(d for *_, d in played)}')
    print(f'  value head at t=0 (mean per agent) : {values.mean(0).round(1)}')
    print(f'  return, policy (mean)              : {returns.mean(0).round(1)}  (std {returns.std(0).round(1)})')
    print(f'  return, random actions (mean)      : {random.mean(0).round(1)}')


if __name__ == '__main__':
    main()
