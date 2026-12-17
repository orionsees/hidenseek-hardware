'''
PyTorch re-implementation of the TF1 layers used by the hide-and-seek policies.

Every function reproduces the exact TF1.13 semantics of the original
(tf.layers.dense, tf.contrib.layers.layer_norm, BasicLSTMCell, ...), so the
pretrained weights stored in the .npz files can be used unchanged.
Tensor layout follows the original: (batch, time, [entities,] features).
'''
import math

import torch
import torch.nn.functional as F

ACTIVATIONS = {'relu': torch.relu, 'tanh': torch.tanh, '': None, None: None}


def dense(x, params, name, activation=None):
    '''tf.layers.dense: x @ kernel + bias over the last axis. kernel is (in, out).'''
    out = torch.matmul(x, params[name + '/kernel']) + params[name + '/bias']
    act = ACTIVATIONS[activation] if not callable(activation) else activation
    return act(out) if act is not None else out


def tf_layer_norm(x, params, name, begin_norm_axis):
    '''
    tf.contrib.layers.layer_norm with begin_params_axis=-1: normalize over the axes
    from begin_norm_axis on (population variance, epsilon 1e-12), then gamma/beta.
    '''
    axes = tuple(range(begin_norm_axis, x.dim()))
    mean = x.mean(dim=axes, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=axes, keepdim=True)
    out = (x - mean) * torch.rsqrt(var + 1e-12)
    return out * params[name + '/LayerNorm/gamma'] + params[name + '/LayerNorm/beta']


def lstm(x, params, name, c0, h0, forget_bias=1.0):
    '''
    tf.nn.dynamic_rnn with tf.contrib.rnn.BasicLSTMCell (batch-major input).
    Gate order in the fused kernel is (i, j, f, o); forget_bias is added to f.
        x: (B, T, F), c0/h0: (B, units)
    Returns outputs (B, T, units), (c, h).
    '''
    kernel = params[name + '/rnn/basic_lstm_cell/kernel']   # (F + units, 4 * units)
    bias = params[name + '/rnn/basic_lstm_cell/bias']       # (4 * units,)
    c, h = c0, h0
    outputs = []
    for t in range(x.shape[1]):
        gates = torch.matmul(torch.cat([x[:, t], h], dim=-1), kernel) + bias
        i, j, f, o = torch.chunk(gates, 4, dim=-1)
        c = c * torch.sigmoid(f + forget_bias) + torch.sigmoid(i) * torch.tanh(j)
        h = torch.tanh(c) * torch.sigmoid(o)
        outputs.append(h)
    return torch.stack(outputs, dim=1), (c, h)


#################
# Pooling #######
#################

def entity_avg_pooling_masked(x, mask):
    '''x: (B, T, NE, F), mask: (B, T, NE)'''
    mask = mask.unsqueeze(-1)
    return (x * mask).sum(-2) / (mask.sum(-2) + 1e-5)


def entity_max_pooling_masked(x, mask):
    '''x: (B, T, NE, F), mask: (B, T, NE)'''
    mask = mask.unsqueeze(-1)
    has_unmasked_entities = torch.sign(mask.sum(dim=-2, keepdim=True))
    offset = (mask - 1) * 1e9
    return ((x + offset) * has_unmasked_entities).max(dim=-2).values


#################
# Concat Ops ####
#################

def entity_concat(inps):
    '''Concat along the entity axis; 3D inputs (B, T, F) count as a single entity.'''
    inps = [x if x.dim() == 4 else x.unsqueeze(2) for x in inps]
    assert all(x.shape[-1] == inps[0].shape[-1] for x in inps), \
        f"Entities don't have the same feature dimension {[tuple(x.shape) for x in inps]}"
    return torch.cat(inps, dim=-2)


def concat_entity_masks(inps, masks):
    '''Concat masks; a None mask becomes ones of shape (B, T, NE) (or (B, T, 1) for 3D inputs).'''
    assert len(inps) == len(masks), "There should be the same number of inputs as masks"
    new_masks = []
    for inp, mask in zip(inps, masks):
        if mask is None:
            shape = inp.shape[:3] if inp.dim() == 4 else inp.shape[:2] + (1,)
            new_masks.append(torch.ones(shape, dtype=inp.dtype, device=inp.device))
        else:
            new_masks.append(mask)
    return torch.cat(new_masks, dim=-1)


#################
# Transformer ###
#################

def residual_sa_block(inp, mask, params, name, heads, n_embd,
                      layer_norm=False, post_sa_layer_norm=False, n_mlp=1, **unused_init_scales):
    '''Residual self attention over entities. inp: (B, T, NE, F), mask: (B, T, NE) or None.'''
    a = self_attention(inp, mask, params, name + '/self_attention', heads, n_embd, layer_norm=layer_norm)
    x = inp + dense(a, params, name + '/mlp1')
    if post_sa_layer_norm:
        x = tf_layer_norm(x, params, name + '/post_a_layernorm', begin_norm_axis=3)
    if n_mlp > 1:
        mlp = dense(x, params, name + '/mlp2')
    if n_mlp > 2:
        mlp = dense(mlp, params, name + '/mlp3')
    if n_mlp > 1:
        x = x + mlp
    return x


def self_attention(inp, mask, params, name, heads, n_embd, layer_norm=False):
    bs, T, NE, _ = inp.shape
    if mask is not None:
        assert tuple(mask.shape) == (bs, T, NE), \
            f"Mask and input should have the same first 3 dimensions. {tuple(mask.shape)} -- {tuple(inp.shape)}"
        mask = mask.unsqueeze(-2)  # (B, T, 1, NE)
    query, key, value = qkv_embed(inp, params, name + '/qkv_embed', heads, n_embd, layer_norm=layer_norm)
    logits = torch.matmul(query, key) / math.sqrt(n_embd / heads)  # (B, T, heads, NE, NE)
    softmax = stable_masked_softmax(logits, mask)
    att_sum = torch.matmul(softmax, value)  # (B, T, heads, NE, n_embd / heads)
    out = att_sum.permute(0, 1, 3, 2, 4)    # (B, T, NE, heads, n_embd / heads)
    return out.reshape(bs, T, NE, n_embd)


def stable_masked_softmax(logits, mask):
    '''logits: (B, T, heads, NE, NE), mask: (B, T, 1, NE)'''
    if mask is not None:
        mask = mask.unsqueeze(2)  # (B, T, 1, 1, NE)
        logits = logits - (1.0 - mask) * 1e10
    logits = logits - logits.max(dim=-1, keepdim=True).values
    unnormalized_p = torch.exp(logits)
    if mask is not None:
        unnormalized_p = unnormalized_p * mask
    normalized_p = unnormalized_p / (unnormalized_p.sum(dim=-1, keepdim=True) + 1e-10)
    if mask is not None:
        normalized_p = normalized_p * mask
    return normalized_p


def qkv_embed(inp, params, name, heads, n_embd, layer_norm=False):
    bs, T, NE, _ = inp.shape
    if layer_norm:
        inp = tf_layer_norm(inp, params, name + '/pre_sa_layer_norm', begin_norm_axis=3)
    # Queries and keys are interleaved in the last axis: (..., heads, n_embd / heads, 2)
    qk = dense(inp, params, name + '/qk_embed').reshape(bs, T, NE, heads, n_embd // heads, 2)
    query, key = qk[..., 0], qk[..., 1]
    value = dense(inp, params, name + '/v_embed').reshape(bs, T, NE, heads, n_embd // heads)
    query = query.permute(0, 1, 3, 2, 4)  # (B, T, heads, NE, n_embd / heads)
    key = key.permute(0, 1, 3, 4, 2)      # (B, T, heads, n_embd / heads, NE)
    value = value.permute(0, 1, 3, 2, 4)  # (B, T, heads, NE, n_embd / heads)
    return query, key, value


##################
# 1D Convolution #
##################

def circ_conv1d(inp, params, name, filters, kernel_size, activation=''):
    '''
    Circular 1D convolution over the entity axis (tf.layers.conv1d, padding 'valid',
    after wrapping kernel_size // 2 entries around both ends).
        inp: (B, T, NE, F) -> (B, T, NE, filters)
    '''
    B, T, NE, Fin = inp.shape
    num_pad = kernel_size // 2
    x = inp.reshape(B * T, NE, Fin)
    x = torch.cat([x[:, NE - num_pad:], x, x[:, :num_pad]], dim=1)
    kernel = params[name + '/conv1d/kernel']  # TF layout (width, in, out)
    # TF conv1d is a cross-correlation, same as torch.conv1d with weight (out, in, width).
    out = F.conv1d(x.transpose(1, 2), kernel.permute(2, 1, 0), bias=params[name + '/conv1d/bias'])
    out = out.transpose(1, 2)
    act = ACTIVATIONS[activation]
    if act is not None:
        out = act(out)
    return out.reshape(B, T, NE, filters)
