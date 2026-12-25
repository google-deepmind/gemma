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

"""Tests that each config of a model wrapper gets its own `nn.jit` trace."""

import dataclasses

from flax import linen as nn
from gemma import gm
from gemma import peft
import jax
import jax.numpy as jnp
import numpy as np
import pytest

_METHODS = (
    peft.QuantizationMethod.NONE,
    peft.QuantizationMethod.INT8,
    peft.QuantizationMethod.INT4,
)

_TRACES = []


@pytest.fixture(autouse=True)
def _clear_jit_cache():
  # Start without the traces of the other tests.
  jax.clear_caches()


class _JitModel(nn.Module):
  """Model with one layer, which records its traces in `_TRACES`."""

  @nn.jit
  @nn.compact
  def __call__(self, x):
    _TRACES.append(1)
    return nn.Dense(3, use_bias=False)(x)


def _apply(model, params, x, method):
  wrapper = gm.nn.QuantizationAwareWrapper(method=method, model=model)
  return wrapper.apply(params, x)


def test_methods_in_one_process():
  config = dataclasses.replace(
      gm.nn.Gemma3_4B.config,
      num_embed=13,
      embed_dim=32,
      hidden_dim=64,
      num_heads=4,
      num_kv_heads=1,
      head_dim=16,
      vision_encoder=None,
      attention_types=gm.nn.Gemma3_4B.config.attention_types[:1],
  )
  model = gm.nn.Gemma3_4B(config=config, dtype=jnp.float32)
  tokens = jnp.asarray([[2, 5, 6, 7]])
  params = model.init(jax.random.key(0), tokens)

  expected = []
  for method in _METHODS:
    jax.clear_caches()
    expected.append(_apply(model, params, tokens, method).logits)
  assert not np.allclose(expected[0], expected[1])
  assert not np.allclose(expected[0], expected[2])

  jax.clear_caches()
  for _ in range(2):
    for method, logits in zip(_METHODS, expected):
      actual = _apply(model, params, tokens, method).logits
      np.testing.assert_allclose(actual, logits, rtol=1e-6)


def test_one_trace_for_each_method():
  x = jnp.eye(4)
  model = _JitModel()
  params = model.init(jax.random.key(0), x)

  _TRACES.clear()
  for _ in range(3):
    for method in _METHODS:
      _apply(model, params, x, method)
  assert len(_TRACES) == len(_METHODS)


def test_gradient_uses_the_method():
  x = jnp.eye(4)
  model = _JitModel()
  params = model.init(jax.random.key(0), x)

  def loss(params, method):
    return jnp.sum(_apply(model, params, x, method) ** 2)

  for method in _METHODS:
    kernel = peft.simulate_quantize(
        params['params']['Dense_0']['kernel'], method
    )
    grads = jax.grad(loss)(params, method)
    np.testing.assert_allclose(
        grads['params']['Dense_0']['kernel'], 2 * kernel, rtol=1e-6
    )


def test_lora_configs_in_one_process():
  x = jnp.eye(4)
  model = _JitModel()

  def init(rank, dtype):
    params = gm.nn.LoRA(rank=rank, dtype=dtype, model=model).init(
        jax.random.key(0), x
    )
    return params['params']['Dense_0']['lora']['a']

  configs = [(2, jnp.bfloat16), (3, jnp.bfloat16), (3, jnp.float32)]
  _TRACES.clear()
  for _ in range(2):
    for rank, dtype in configs:
      a = init(rank, dtype)
      assert a.shape == (4, rank)
      assert a.dtype == dtype
  assert len(_TRACES) == len(configs)
