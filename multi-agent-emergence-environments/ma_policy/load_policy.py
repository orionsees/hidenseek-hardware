import io
import os
import pickle
from collections import OrderedDict

import numpy as np
import torch

from mujoco_worldgen.gym_compat import spaces
from ma_policy.ma_policy import MAPolicy


class _PolicyArgsUnpickler(pickle.Unpickler):
    '''
    The .npz files store the policy constructor args as a cloudpickle containing
    gym 0.10-era spaces. Map those classes to mujoco_worldgen.gym_compat and refuse
    everything else, so loading a policy file never executes arbitrary code.
    '''
    _ALLOWED = {
        ('gym.spaces.box', 'Box'): spaces.Box,
        ('gym.spaces.dict_space', 'Dict'): spaces.Dict,
        ('gym.spaces.discrete', 'Discrete'): spaces.Discrete,
        ('gym.spaces.multi_discrete', 'MultiDiscrete'): spaces.MultiDiscrete,
        ('gym.spaces.tuple_space', 'Tuple'): spaces.Tuple,
        ('collections', 'OrderedDict'): OrderedDict,
        ('numpy', 'ndarray'): np.ndarray,
        ('numpy', 'dtype'): np.dtype,
        ('numpy.core.multiarray', '_reconstruct'): np._core.multiarray._reconstruct,
        ('numpy._core.multiarray', '_reconstruct'): np._core.multiarray._reconstruct,
    }

    def find_class(self, module, name):
        try:
            return self._ALLOWED[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(f'Refusing to load {module}.{name} from a policy file')


def _weight_name(key):
    '''policy/policy_net//dense6-0/kernel:0 -> policy_net/dense6-0/kernel'''
    name = os.path.normpath(key)
    if name.endswith(':0'):
        name = name[:-2]
    return name.split('/', 1)[1]


def load_policy(path, env=None, scope='policy'):
    '''
    Load a policy saved by the original TF code (.npz).
        path (string): policy path
        env: if given, the policy uses this env's observation and action spaces
        scope (string): kept for API compatibility (names of the stored weights
            are resolved relative to their own base scope)
    '''
    # Same as the original TF session config (1 intra/inter-op thread): the network is
    # small, and multi-threading only adds overhead and contention between processes.
    if torch.get_num_threads() > 1:
        torch.set_num_threads(1)

    policy_dict = dict(np.load(path))
    raw = policy_dict.pop('policy_fn_and_args')
    policy_args = _PolicyArgsUnpickler(io.BytesIO(raw.tobytes())).load()['args']
    policy_args['scope'] = scope
    if env is not None:
        policy_args['ob_space'] = env.observation_space
        policy_args['ac_space'] = env.action_space
    policy_dict.pop('version', None)

    policy = MAPolicy(**policy_args)
    policy.load_weights({_weight_name(k): v for k, v in policy_dict.items()})
    policy.eval()
    return policy
