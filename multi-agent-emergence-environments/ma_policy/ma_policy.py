'''
PyTorch port of the multi-agent policy (originally TF1 + baselines).

Inference only: the network, observation normalization, action heads and
recurrent state reproduce the original graph so the released .npz weights can
be run on the MuJoCo 4 environments. All parameters are kept in one
nn.ParameterDict keyed by their original TF variable names (relative to the
policy scope), e.g. 'policy_net/dense6-0/kernel'.
'''
import logging
from collections import OrderedDict
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn

from mujoco_worldgen.gym_compat import spaces
from ma_policy.graph_construct import construct_graph, construct_schemas_zero_state, required_params

EMA_EPSILON = 1e-6


class MAPolicy(nn.Module):
    '''
        Args:
            scope: base scope name of the weights ('policy')
            ob_space: observation space of a SINGLE agent (Dict space)
            ac_space: multi-agent action space: Dict of Tuple spaces (one entry per agent)
            network_spec / v_network_spec: layer specs, see graph_construct.construct_graph
            stochastic: sample actions if True, else take the mode (all released
                policies were saved with stochastic=False)
        Other arguments of the original (weight_decay, normalize, ema_beta, ...) only
        mattered for training and are accepted and ignored.
    '''
    def __init__(self, scope='policy', *, ob_space, ac_space, network_spec, v_network_spec=None,
                 stochastic=True, gaussian_fixed_var=True, **unused_training_kwargs):
        super().__init__()
        self.scope = scope
        self.ob_space = ob_space
        self.network_spec = network_spec
        self.v_network_spec = v_network_spec or network_spec
        self.stochastic = stochastic
        self.gaussian_fixed_var = gaussian_fixed_var

        assert isinstance(ac_space, spaces.Dict)
        assert isinstance(ob_space, spaces.Dict)
        assert 'observation_self' in ob_space.spaces
        # Multi-agent action space -> single-agent action space
        self.ac_space = OrderedDict((k, v.spaces[0]) for k, v in ac_space.spaces.items())

        # Normalized observation keys: everything except masks
        self.normalized_keys = [k for k in ob_space.spaces.keys() if k == 'observation_self' or 'mask' not in k]

        self.zero_state = OrderedDict()
        self.zero_state.update(construct_schemas_zero_state(self.v_network_spec, 'vpred_net'))
        self.zero_state.update(construct_schemas_zero_state(self.network_spec, 'policy_net'))
        self.state_keys = list(self.zero_state.keys())

        self.params = nn.ParameterDict()
        self._generator = torch.Generator().manual_seed(np.random.randint(2 ** 31))
        self.reset()

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    @staticmethod
    def _norm_scope(key):
        return 'normalize_self_obs/obsfilter' if key == 'observation_self' else f'normalize_{key}/obsfilter/{key}'

    def required_param_names(self):
        names = required_params(self.v_network_spec, 'vpred_net') + required_params(self.network_spec, 'policy_net')
        for key in self.normalized_keys:
            names += [self._norm_scope(key) + s for s in ('/mean', '/sq', '/debiasing_term')]
        names += ['vpred_out0/dense/kernel', 'vpred_out0/dense/bias',
                  'vpred_out0/value0filter/mean', 'vpred_out0/value0filter/sq',
                  'vpred_out0/value0filter/debiasing_term']
        for k, space in self.ac_space.items():
            names += [f'policy_out/{k}/dense/kernel', f'policy_out/{k}/dense/bias']
            if self.gaussian_fixed_var and isinstance(space, spaces.Box):
                names.append(f'policy_out/{k}/logstd')
        return names

    def load_weights(self, weights):
        '''weights: dict name -> np.ndarray, names relative to the policy scope without ':0'.'''
        required = self.required_param_names()
        weights = dict(weights)
        # Like the original loader: normalizer statistics of observation keys the policy
        # was not trained with are initialized to their initial value (zeros) with a warning.
        # Such keys are normalized but not consumed by the network.
        for n in required:
            if n not in weights and '/obsfilter/' in n:
                logging.warning(f'{n} was not found in weights dict. This will be reinitialized.')
                if n.startswith('normalize_self_obs/'):
                    shape = self.ob_space.spaces['observation_self'].shape
                else:
                    shape = self.ob_space.spaces[n.split('/')[2]].shape[1:]
                weights[n] = np.zeros(shape, dtype=np.float32)
        missing = [n for n in required if n not in weights]
        if missing:
            raise KeyError(f'Weights missing from policy file: {missing}')
        unused = sorted(set(weights) - set(required))
        if unused:
            raise KeyError(f'Weights in policy file not used by the network: {unused}')
        for name in required:
            value = torch.as_tensor(np.asarray(weights[name], dtype=np.float32))
            trainable = not any(s in name for s in ('obsfilter', 'value0filter'))
            self.params[name] = nn.Parameter(value, requires_grad=trainable)

    # ------------------------------------------------------------------
    # Network
    # ------------------------------------------------------------------
    def _ema_mean_std(self, scope):
        debias = torch.clamp(self.params[scope + '/debiasing_term'], min=EMA_EPSILON)
        mean = self.params[scope + '/mean'] / debias
        sq = self.params[scope + '/sq'] / debias
        std = torch.sqrt(torch.clamp(sq - mean ** 2, min=1e-2))
        return mean, std

    def _normalize_inputs(self, inputs):
        out = dict(inputs)
        for key in self.normalized_keys:
            mean, std = self._ema_mean_std(self._norm_scope(key))
            out[key] = torch.clamp((inputs[key] - mean) / std, -5.0, 5.0)
        return out

    def forward(self, inputs):
        '''
        inputs: dict of float tensors with shape (batch, time, ...) for every observation
            key plus the recurrent state keys (batch, units).
        Returns (dict action key -> pd params (batch, time, n)), value (batch, time), new state.
        '''
        processed = self._normalize_inputs(inputs)
        vpred_nodes, vpred_state = construct_graph(processed, self.v_network_spec, self.params, 'vpred_net')
        pi_nodes, pi_state = construct_graph(processed, self.network_spec, self.params, 'policy_net')

        vpred = (torch.matmul(vpred_nodes['main'], self.params['vpred_out0/dense/kernel'])
                 + self.params['vpred_out0/dense/bias']).squeeze(-1)
        v_mean, v_std = self._ema_mean_std('vpred_out0/value0filter')
        vpred = v_mean + vpred * v_std

        pdparams = OrderedDict()
        for k, space in self.ac_space.items():
            out = torch.matmul(pi_nodes['main'], self.params[f'policy_out/{k}/dense/kernel']) \
                + self.params[f'policy_out/{k}/dense/bias']
            if self.gaussian_fixed_var and isinstance(space, spaces.Box):
                out = torch.cat([out, out * 0.0 + self.params[f'policy_out/{k}/logstd']], dim=-1)
            pdparams[k] = out

        state = OrderedDict()
        state.update(vpred_state)
        state.update(pi_state)
        return pdparams, vpred, state

    # ------------------------------------------------------------------
    # Action distributions (baselines CategoricalPd / MultiCategoricalPd / DiagGaussianPd)
    # ------------------------------------------------------------------
    def _categorical_sample(self, logits):
        if not self.stochastic:
            return torch.argmax(logits, dim=-1)
        u = torch.rand(logits.shape, generator=self._generator)
        return torch.argmax(logits - torch.log(-torch.log(u)), dim=-1)

    @staticmethod
    def _categorical_logp(logits, action):
        return torch.log_softmax(logits, dim=-1).gather(-1, action.unsqueeze(-1)).squeeze(-1)

    def _sample(self, space, flat):
        '''Returns (action, logp).'''
        if isinstance(space, spaces.Discrete):
            ac = self._categorical_sample(flat)
            return ac, self._categorical_logp(flat, ac)
        if isinstance(space, spaces.MultiDiscrete):
            parts = torch.split(flat, [int(n) for n in space.nvec], dim=-1)
            acs = [self._categorical_sample(p) for p in parts]
            logp = sum(self._categorical_logp(p, a) for p, a in zip(parts, acs))
            return torch.stack(acs, dim=-1), logp
        if isinstance(space, spaces.Box):
            mean, logstd = torch.chunk(flat, 2, dim=-1)
            std = torch.exp(logstd)
            ac = mean + std * torch.randn(mean.shape, generator=self._generator) if self.stochastic else mean
            logp = -0.5 * (((ac - mean) / std) ** 2).sum(-1) - 0.5 * np.log(2.0 * np.pi) * mean.shape[-1] \
                - logstd.sum(-1)
            return ac, logp
        raise NotImplementedError(f'Action space {space} not supported')

    # ------------------------------------------------------------------
    # Original public API
    # ------------------------------------------------------------------
    def reset(self):
        self.state = deepcopy(self.zero_state)

    def set_state(self, state):
        self.state = deepcopy(state)

    def seed(self, seed):
        self._generator.manual_seed(int(seed))

    @torch.no_grad()
    def act(self, observation, extra_feed_dict=None):
        '''
        observation: dict of numpy arrays with leading agent (= batch) dimension.
        Returns (actions dict with leading agent dim, info dict with vpred, ac_logp, state).
        '''
        n_agents = observation['observation_self'].shape[0]
        for k, v in self.state.items():
            assert v.shape[0] == 1 or v.shape[0] == n_agents
            if v.shape[0] == 1 and v.shape[0] != n_agents:
                self.state[k] = np.repeat(v, n_agents, 0)

        inputs = {}
        for k in self.ob_space.spaces.keys():
            # add the time dimension; masks arrive as bools
            inputs[k] = torch.as_tensor(np.asarray(observation[k], dtype=np.float32)).unsqueeze(1)
        for k in self.state_keys:
            inputs[k] = torch.as_tensor(np.asarray(self.state[k], dtype=np.float32))

        pdparams, vpred, state = self(inputs)
        actions, logp = OrderedDict(), 0.0
        for k, space in self.ac_space.items():
            ac, lp = self._sample(space, pdparams[k])
            actions[k] = ac.squeeze(1).numpy()
            logp = logp + lp
        self.state = OrderedDict((k, v.numpy()) for k, v in state.items())
        info = {'vpred': vpred.squeeze(1).numpy(),
                'ac_logp': logp.squeeze(1).numpy(),
                'state': self.state}
        return actions, info
