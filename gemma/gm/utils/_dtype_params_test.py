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

"""Tests for the params dtype context manager."""

from typing import Any

from flax import linen as nn
from gemma.gm.utils import _dtype_params
import jax
import jax.numpy as jnp
import pytest


class _Param(nn.Module):
  """Module with a single param, created with `init_fn(rng, *args, **kwargs)`."""

  init_fn: Any
  args: tuple[Any, ...] = ()
  kwargs: Any = None

  @nn.compact
  def __call__(self):
    return self.param('p', self.init_fn, *self.args, **(self.kwargs or {}))


def _init(module):
  return module.init_with_output(jax.random.key(0))[0]


@pytest.mark.parametrize('dtype', [None, jnp.bfloat16])
@pytest.mark.parametrize(
    'module',
    [
        _Param(lambda rng: jnp.full((), 2.0)),
        _Param(lambda rng, *, value: jnp.full((), value), kwargs={'value': 2.0}),
    ],
    ids=['no_args', 'other_kwargs'],
)
def test_init_fn_without_shape(module, dtype):
  with _dtype_params.initialize_param_with_dtype(dtype):
    param = _init(module)
  assert param == 2.0
  assert param.dtype == jnp.float32


def test_default_dtype_of_init_fn_is_kept():
  module = _Param(nn.initializers.normal(dtype=jnp.float16), ((3,),))
  assert _init(module).dtype == jnp.float16


@pytest.mark.parametrize(
    'module',
    [
        _Param(nn.initializers.ones, ((3,),)),
        _Param(nn.initializers.ones, ((3,), jnp.float32)),
        _Param(nn.initializers.ones, ((3,),), {'dtype': jnp.float32}),
        _Param(
            nn.initializers.ones, (), {'shape': (3,), 'dtype': jnp.float32}
        ),
    ],
    ids=['no_dtype', 'dtype', 'dtype_kwarg', 'shape_and_dtype_kwargs'],
)
def test_dtype_is_overwritten(module):
  assert _init(module).dtype == jnp.float32

  with _dtype_params.initialize_param_with_dtype(jnp.bfloat16):
    param = _init(module)
  assert param.shape == (3,)
  assert param.dtype == jnp.bfloat16
