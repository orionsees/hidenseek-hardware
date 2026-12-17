'''
Builds the policy / value networks from the layer spec stored with each policy
(PyTorch port of the original TF1 construct_tf_graph).

Parameters are looked up by their original TF variable names, relative to the
policy scope, e.g. 'policy_net/dense6-0/kernel'. See construct_graph for the
supported layer types.
'''
import os
from collections import OrderedDict
from copy import deepcopy

import numpy as np
import torch

from ma_policy.layers import (dense, lstm, tf_layer_norm, entity_avg_pooling_masked,
                              entity_max_pooling_masked, entity_concat, concat_entity_masks,
                              residual_sa_block, circ_conv1d)


def _join(*parts):
    return os.path.normpath('/'.join(p for p in parts if p))


def lstm_state_keys(scope, i):
    return scope + f'_lstm{i}_state_c', scope + f'_lstm{i}_state_h'


def construct_graph(all_inputs, spec, params, scope=''):
    '''
    Run the network described by `spec` on `all_inputs`.
        all_inputs (dict of torch tensors) -- normalized observations plus recurrent states
        spec (list of dicts) -- network specification (same format as the TF version):
            dense, lstm, concat, entity_concat, residual_sa_block, entity_pooling,
            circ_conv1d, flatten_outer, layernorm
        params -- mapping from TF variable name (relative to the policy scope) to tensor
        scope (string) -- 'policy_net' or 'vpred_net'
    Returns (dict of node tensors, OrderedDict of new recurrent states).
    '''
    inp = dict(all_inputs)
    inp['main'] = inp['observation_self']
    state_out = OrderedDict()
    for i, layer in enumerate(spec):
        layer = deepcopy(layer)
        layer_type = layer.pop('layer_type')
        prefix = _join(scope, layer.pop('scope', ''))
        nodes_in = layer.pop('nodes_in', ['main'])
        nodes_out = layer.pop('nodes_out', ['main'])
        try:
            if layer_type == 'dense':
                assert len(nodes_in) == len(nodes_out), \
                    f"Dense layer must have same number of nodes in as nodes out. {nodes_in} {nodes_out}"
                layer_name = layer.pop('layer_name', f'dense{i}')
                activation = layer.pop('activation')
                layer.pop('units')
                assert not layer, f'unsupported dense options {layer}'
                for j in range(len(nodes_in)):
                    inp[nodes_out[j]] = dense(inp[nodes_in[j]], params, _join(prefix, f'{layer_name}-{j}'),
                                              activation=activation)
            elif layer_type == 'lstm':
                assert len(nodes_in) == len(nodes_out) == 1
                layer_name = layer.pop('layer_name', f'lstm{i}')
                key_c, key_h = lstm_state_keys(scope, i)
                inp[nodes_out[0]], (c, h) = lstm(inp[nodes_in[0]], params, _join(prefix, layer_name),
                                                 inp[key_c], inp[key_h])
                state_out[key_c] = c
                state_out[key_h] = h
            elif layer_type == 'concat':
                assert len(nodes_out) == 1 and len(nodes_in) == 2
                inp0, inp1 = inp[nodes_in[0]], inp[nodes_in[1]]
                assert inp0.dim() == inp1.dim() or inp0.dim() == inp1.dim() - 1, \
                    f"shapes were {nodes_in[0]}:{tuple(inp0.shape)}, {nodes_in[1]}:{tuple(inp1.shape)}"
                if inp0.dim() == inp1.dim() - 1:
                    # tile inp0 along the second to last dimension of inp1
                    inp0 = inp0.unsqueeze(-2).expand(*inp1.shape[:-1], inp0.shape[-1])
                inp[nodes_out[0]] = torch.cat([inp0, inp1], dim=-1)
            elif layer_type == 'entity_concat':
                ec_inps = [inp[node_in] for node_in in nodes_in]
                inp[nodes_out[0]] = entity_concat(ec_inps)
                if 'masks_in' in layer:
                    masks_in = [inp[m] if m is not None else None for m in layer['masks_in']]
                    inp[layer['mask_out']] = concat_entity_masks(ec_inps, masks_in)
            elif layer_type == 'residual_sa_block':
                assert len(nodes_in) == 1, "self attention should only have one input"
                layer_name = layer.pop('layer_name', f'self-attention{i}')
                internal_layer_name = layer.pop('internal_layer_name', f'residual_sa_block{i}')
                mask = inp[layer.pop('mask')] if 'mask' in layer else None
                inp[nodes_out[0]] = residual_sa_block(inp[nodes_in[0]], mask, params,
                                                      _join(prefix, layer_name, internal_layer_name),
                                                      **layer)
            elif layer_type == 'entity_pooling':
                pool_type = layer.get('type', 'avg_pooling')
                assert pool_type in ['avg_pooling', 'max_pooling'], f'Pooling type {pool_type} not available.'
                x = inp[nodes_in[0]]
                if 'mask' in layer:
                    mask = inp[layer['mask']]
                    assert mask.shape[-1] == x.shape[-2], \
                        f"Outer dim of mask must match second to last dim of input. {tuple(mask.shape)} {tuple(x.shape)}"
                    pool = entity_avg_pooling_masked if pool_type == 'avg_pooling' else entity_max_pooling_masked
                    inp[nodes_out[0]] = pool(x, mask)
                else:
                    inp[nodes_out[0]] = x.mean(-2) if pool_type == 'avg_pooling' else x.max(-2).values
            elif layer_type == 'circ_conv1d':
                assert len(nodes_in) == len(nodes_out) == 1
                layer_name = layer.pop('layer_name', f'circ_conv1d{i}')
                inp[nodes_out[0]] = circ_conv1d(inp[nodes_in[0]], params, _join(prefix, layer_name), **layer)
            elif layer_type == 'flatten_outer':
                x = inp[nodes_in[0]]
                inp[nodes_out[0]] = x.reshape(x.shape[0], x.shape[1], int(np.prod(x.shape[2:])))
            elif layer_type == 'layernorm':
                layer_name = layer.pop('layer_name', f'layernorm{i}')
                inp[nodes_out[0]] = tf_layer_norm(inp[nodes_in[0]], params, _join(prefix, layer_name),
                                                  begin_norm_axis=2)
            else:
                raise NotImplementedError(f"Layer type -- {layer_type} -- not yet implemented")
        except Exception as e:
            raise RuntimeError(f"Error in {layer_type} layer {i}: {layer}\n"
                               f"Nodes in: {nodes_in}, Nodes out: {nodes_out}") from e
    return inp, state_out


def construct_schemas_zero_state(spec, scope=''):
    '''Zero recurrent state (shape (1, units)) for every LSTM layer in the spec.'''
    zero_states = OrderedDict()
    for i, layer in enumerate(spec):
        if layer['layer_type'] == 'lstm':
            key_c, key_h = lstm_state_keys(scope, i)
            zero_states[key_c] = np.zeros((1, layer['units']), dtype=np.float32)
            zero_states[key_h] = np.zeros((1, layer['units']), dtype=np.float32)
    return zero_states


def required_params(spec, scope=''):
    '''Names of all parameters a spec needs (used to check a weights file before running).'''
    names = []
    for i, layer in enumerate(spec):
        layer = dict(layer)
        t = layer['layer_type']
        prefix = _join(scope, layer.get('scope', ''))
        if t == 'dense':
            for j in range(len(layer.get('nodes_in', ['main']))):
                base = _join(prefix, f"{layer.get('layer_name', f'dense{i}')}-{j}")
                names += [base + '/kernel', base + '/bias']
        elif t == 'lstm':
            base = _join(prefix, layer.get('layer_name', f'lstm{i}'), 'rnn/basic_lstm_cell')
            names += [base + '/kernel', base + '/bias']
        elif t == 'residual_sa_block':
            base = _join(prefix, layer.get('layer_name', f'self-attention{i}'),
                         layer.get('internal_layer_name', f'residual_sa_block{i}'))
            qkv = base + '/self_attention/qkv_embed'
            names += [qkv + '/qk_embed/kernel', qkv + '/qk_embed/bias',
                      qkv + '/v_embed/kernel', qkv + '/v_embed/bias',
                      base + '/mlp1/kernel', base + '/mlp1/bias']
            if layer.get('layer_norm', False):
                names += [qkv + '/pre_sa_layer_norm/LayerNorm/beta', qkv + '/pre_sa_layer_norm/LayerNorm/gamma']
            if layer.get('post_sa_layer_norm', False):
                names += [base + '/post_a_layernorm/LayerNorm/beta', base + '/post_a_layernorm/LayerNorm/gamma']
            for k in range(2, layer.get('n_mlp', 1) + 1):
                if k <= 3:
                    names += [base + f'/mlp{k}/kernel', base + f'/mlp{k}/bias']
        elif t == 'circ_conv1d':
            base = _join(prefix, layer.get('layer_name', f'circ_conv1d{i}'), 'conv1d')
            names += [base + '/kernel', base + '/bias']
        elif t == 'layernorm':
            base = _join(prefix, layer.get('layer_name', f'layernorm{i}'), 'LayerNorm')
            names += [base + '/beta', base + '/gamma']
    return names
