"""
gym 0.12-style spaces (Box, Discrete, MultiDiscrete, Tuple, Dict).

Kept close to the original semantics this code base relies on:
  * Dict built from a plain dict sorts its keys (OrderedDict keeps order).
  * Tuple.spaces is a mutable list (wrappers replace sub-spaces in place).
"""
from collections import OrderedDict

import numpy as np


class Space(object):
    def __init__(self, shape=None, dtype=None):
        self.shape = None if shape is None else tuple(shape)
        self.dtype = None if dtype is None else np.dtype(dtype)
        self.np_random = None
        self.seed()

    def seed(self, seed=None):
        self.np_random = np.random.RandomState(seed)
        return [seed]

    def sample(self):
        raise NotImplementedError

    def contains(self, x):
        raise NotImplementedError

    def __contains__(self, x):
        return self.contains(x)


class Box(Space):
    def __init__(self, low=None, high=None, shape=None, dtype=np.float32):
        if shape is None:
            low, high = np.asarray(low), np.asarray(high)
            assert low.shape == high.shape, 'box dimension mismatch'
            shape = low.shape
        else:
            shape = tuple(shape)
            low = np.broadcast_to(np.asarray(low), shape)
            high = np.broadcast_to(np.asarray(high), shape)
        super().__init__(shape, dtype)
        self.low = np.array(low, dtype=self.dtype)
        self.high = np.array(high, dtype=self.dtype)

    def sample(self):
        if self.dtype.kind == 'f':
            low = np.where(np.isfinite(self.low), self.low, -1.0)
            high = np.where(np.isfinite(self.high), self.high, 1.0)
            return self.np_random.uniform(low=low, high=high, size=self.shape).astype(self.dtype)
        return self.np_random.randint(self.low.astype(np.int64),
                                      self.high.astype(np.int64) + 1,
                                      size=self.shape).astype(self.dtype)

    def contains(self, x):
        if isinstance(x, list):
            x = np.array(x)
        return x.shape == self.shape and bool(np.all(x >= self.low)) and bool(np.all(x <= self.high))

    def __repr__(self):
        return 'Box' + str(self.shape)

    def __eq__(self, other):
        return isinstance(other, Box) and self.shape == other.shape and \
            np.allclose(self.low, other.low) and np.allclose(self.high, other.high)


class Discrete(Space):
    def __init__(self, n):
        self.n = int(n)
        super().__init__((), np.int64)

    def sample(self):
        return self.np_random.randint(self.n)

    def contains(self, x):
        if isinstance(x, (int, np.integer)):
            as_int = int(x)
        elif isinstance(x, np.ndarray) and x.dtype.kind in 'iu' and x.shape == ():
            as_int = int(x)
        else:
            return False
        return 0 <= as_int < self.n

    def __repr__(self):
        return 'Discrete(%d)' % self.n

    def __eq__(self, other):
        return isinstance(other, Discrete) and self.n == other.n


class MultiDiscrete(Space):
    def __init__(self, nvec):
        nvec = np.asarray(nvec)
        assert (nvec > 0).all(), 'nvec (counts) have to be positive'
        self.nvec = nvec.astype(np.int64)
        super().__init__(self.nvec.shape, np.int64)

    def sample(self):
        return (self.np_random.random_sample(self.nvec.shape) * self.nvec).astype(self.dtype)

    def contains(self, x):
        x = np.asarray(x)
        return x.shape == self.shape and x.dtype.kind in 'ui' and \
            bool((0 <= x).all()) and bool((x < self.nvec).all())

    def __repr__(self):
        return 'MultiDiscrete({})'.format(self.nvec)

    def __eq__(self, other):
        return isinstance(other, MultiDiscrete) and np.array_equal(self.nvec, other.nvec)


class Tuple(Space):
    def __init__(self, spaces):
        self.spaces = list(spaces)
        super().__init__(None, None)

    def seed(self, seed=None):
        for space in getattr(self, 'spaces', []):
            space.seed(seed)
        return [seed]

    def sample(self):
        return tuple(space.sample() for space in self.spaces)

    def contains(self, x):
        if isinstance(x, (list, np.ndarray)):
            x = tuple(x)
        return isinstance(x, tuple) and len(x) == len(self.spaces) and \
            all(space.contains(part) for space, part in zip(self.spaces, x))

    def __getitem__(self, index):
        return self.spaces[index]

    def __len__(self):
        return len(self.spaces)

    def __repr__(self):
        return 'Tuple(' + ', '.join(str(s) for s in self.spaces) + ')'

    def __eq__(self, other):
        return isinstance(other, Tuple) and self.spaces == other.spaces


class Dict(Space):
    def __init__(self, spaces=None, **spaces_kwargs):
        assert (spaces is None) or (not spaces_kwargs), \
            'Use either Dict(spaces=dict(...)) or Dict(foo=x, bar=z)'
        if spaces is None:
            spaces = spaces_kwargs
        if isinstance(spaces, dict) and not isinstance(spaces, OrderedDict):
            spaces = OrderedDict(sorted(list(spaces.items())))
        if isinstance(spaces, list):
            spaces = OrderedDict(spaces)
        self.spaces = spaces
        super().__init__(None, None)

    def seed(self, seed=None):
        for space in getattr(self, 'spaces', {}).values():
            space.seed(seed)
        return [seed]

    def sample(self):
        return OrderedDict([(k, space.sample()) for k, space in self.spaces.items()])

    def contains(self, x):
        if not isinstance(x, dict) or len(x) != len(self.spaces):
            return False
        for k, space in self.spaces.items():
            if k not in x or not space.contains(x[k]):
                return False
        return True

    def __getitem__(self, key):
        return self.spaces[key]

    def __iter__(self):
        return iter(self.spaces)

    def __repr__(self):
        return 'Dict(' + ', '.join(str(k) + ':' + str(s) for k, s in self.spaces.items()) + ')'

    def __eq__(self, other):
        return isinstance(other, Dict) and self.spaces == other.spaces
