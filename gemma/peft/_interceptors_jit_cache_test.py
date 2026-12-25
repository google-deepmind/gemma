# Copyright 2026 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests that each `replace_module_fn` gets its own `nn.jit` trace."""

import functools

from flax import linen as nn
from gemma import peft
import jax
import jax.numpy as jnp
import numpy as np
import pytest

_TRACES = []


@pytest.fixture(autouse=True)
def _clear_caches():
  # Start without the traces of the other tests.
  jax.clear_caches()
  _TRACES.clear()


class _JitModel(nn.Module):
  """Model with two layers, which records its traces in `_TRACES`."""

  @nn.jit
  @nn.compact
  def __call__(self, x):
    _TRACES.append(1)
    x = nn.Dense(3, use_bias=False, name='a')(x)
    return nn.Dense(3, use_bias=False, name='b')(x)


def _set_features(module, features, layer='a'):
  if isinstance(module, nn.Dense) and module.name == layer:
    # `features` can be a number, a list or an array.
    return nn.Dense(int(np.sum(features)), use_bias=False, name=layer)
  return module


def _set_features_by_class(module, features):
  return _set_features(module, features.get(type(module)))


def _features(*replace_fns):
  """Returns the features of both layers, with one interceptor per function."""
  if replace_fns:
    with peft.ModuleInterceptor(replace_fns[0]):
      return _features(*replace_fns[1:])
  params = _JitModel().init(jax.random.key(0), jnp.ones((1, 4)))['params']
  (a,), (b,) = jax.tree.leaves(params['a']), jax.tree.leaves(params['b'])
  return a.shape[-1], b.shape[-1]


def test_functions():
  def two(module):
    return _set_features(module, 2)

  def five(module):
    return _set_features(module, 5)

  for _ in range(2):
    assert _features() == (3, 3)
    assert _features(two) == (2, 3)
    assert _features(five) == (5, 3)
  assert len(_TRACES) == 3


@pytest.mark.parametrize(
    'values',
    [(2, 5), ([1, 1], [2, 3]), (1, True)],
    ids=['number', 'list', 'type'],
)
def test_partial_with_the_same_arguments_has_one_trace(values):
  for _ in range(2):
    for value in values:
      fn = functools.partial(_set_features, features=value)
      assert _features(fn) == (np.sum(value), 3)
  assert len(_TRACES) == len(values)


def test_partial_with_an_array():
  for value in (np.array([1, 1]), np.array([2, 3])):
    fn = functools.partial(_set_features, features=value)
    assert _features(fn) == (value.sum(), 3)


def test_partial_with_a_dict_of_classes():
  # `jax.tree.flatten` cannot sort the keys of this dict.
  for value in (2, 5):
    fn = functools.partial(
        _set_features_by_class, features={nn.Dense: value, nn.Einsum: 1}
    )
    assert _features(fn) == (value, 3)


def test_nested():
  def set_a(features):
    return functools.partial(_set_features, features=features, layer='a')

  def set_b(features):
    return functools.partial(_set_features, features=features, layer='b')

  for _ in range(2):
    assert _features(set_a(2)) == (2, 3)
    assert _features(set_a(2), set_b(2)) == (2, 2)
    assert _features(set_a(2), set_b(5)) == (2, 5)
    assert _features(set_a(5), set_b(5)) == (5, 5)
  assert len(_TRACES) == 4
