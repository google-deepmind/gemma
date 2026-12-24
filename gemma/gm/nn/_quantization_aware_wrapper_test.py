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

"""Tests for gm.nn.QuantizationAwareWrapper with various Einsum layers."""

import dataclasses

from flax import linen as nn
from gemma import gm
from gemma import peft
from gemma.gm.nn import _layers
from gemma.gm.nn.gemma3n import _layers as _gemma3n_layers
from gemma.gm.nn.gemma4 import _layers as _gemma4_layers
import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _clear_jit_cache():
  # The `nn.jit` cache of the models ignores the method of the wrapper.
  jax.clear_caches()


class _Model(nn.Module):
  """Model with a single Einsum layer."""

  layer: nn.Module

  def __call__(self, x):
    return self.layer('bi,io->bo', x)


@pytest.mark.parametrize(
    'layer',
    [
        _layers.Einsum(shape=(4, 3)),
        _gemma3n_layers.Einsum(shape=(4, 3)),
        _gemma3n_layers.Einsum(shape=(4, 3), w_scale=0.5),
        _gemma4_layers.Einsum(shape=(4, 3)),
        _gemma4_layers.Einsum(shape=(4, 3), w_scale=0.5),
    ],
    ids=['gemma3', 'gemma3n', 'gemma3n_w_scale', 'gemma4', 'gemma4_w_scale'],
)
def test_einsum_weights_are_quantized(layer):
  x = jnp.eye(4)  # The output is the weight.
  model = _Model(layer)
  params = model.init(jax.random.key(0), x)
  weight = model.apply(params, x)

  method = peft.QuantizationMethod.INT4
  wrapper = gm.nn.QuantizationAwareWrapper(method=method, model=model)
  output = wrapper.apply(params, x)

  expected = peft.simulate_quantize(weight, method)
  assert not np.allclose(expected, weight)
  np.testing.assert_allclose(output, expected, rtol=1e-6)


@pytest.mark.parametrize(
    ('shape', 'method'),
    [
        ((32, 4), peft.QuantizationMethod.Q4_0),
        ((4, 32), peft.QuantizationMethod.Q4_0_TRANSPOSE),
    ],
)
def test_weight_without_full_blocks_stays_in_float(shape, method):
  x = jnp.eye(shape[0])
  model = _Model(_gemma3n_layers.Einsum(shape=shape))
  params = model.init(jax.random.key(0), x)

  wrapper = gm.nn.QuantizationAwareWrapper(method=method, model=model)
  output = wrapper.apply(params, x)

  np.testing.assert_array_equal(output, model.apply(params, x))


def _small_model(model_cls, **kwargs):
  config = dataclasses.replace(
      model_cls.config,
      num_embed=13,
      embed_dim=32,
      hidden_dim=64,
      num_heads=2,
      num_kv_heads=1,
      head_dim=32,
      per_layer_input_dim=32,
      attention_types=model_cls.config.attention_types[:1],
      kv_cache_sharing_config=None,
      vision_encoder=None,
      **kwargs,
  )
  return model_cls(config=config, dtype=jnp.float32)


def _small_gemma3n():
  return _small_model(
      gm.nn.Gemma3n_E2B, laurel_rank=32, activation_sparsity_pattern=(0.95,)
  )


def _small_gemma4():
  return _small_model(gm.nn.Gemma4_E2B, audio_encoder=None)


def _random_params(model, tokens):
  # `init` sets the norm scales to 0, so the logits of Gemma 3n are all 0.
  params = model.init(jax.random.key(0), tokens)['params']
  leaves, treedef = jax.tree.flatten(params)
  keys = jax.random.split(jax.random.key(1), len(leaves))
  leaves = [
      0.1 * jax.random.normal(key, leaf.shape, leaf.dtype)
      for key, leaf in zip(keys, leaves)
  ]
  return jax.tree.unflatten(treedef, leaves)


@pytest.mark.parametrize(
    'method', [m for m in peft.QuantizationMethod if m != m.NONE]
)
@pytest.mark.parametrize('make_model', [_small_gemma3n, _small_gemma4])
def test_model_is_quantized(make_model, method):
  model = make_model()
  tokens = jnp.asarray([[2, 5, 6, 7]])
  params = _random_params(model, tokens)
  logits = model.apply({'params': params}, tokens).logits

  jax.clear_caches()
  wrapper = gm.nn.QuantizationAwareWrapper(method=method, model=model)
  output = wrapper.apply({'params': params}, tokens).logits

  assert np.isfinite(output).all()
  assert not np.allclose(output, logits, atol=1e-4)


def test_gemma4_checkpoint_layout():
  model = _small_gemma4()
  tokens = jnp.asarray([[2, 5, 6, 7]])
  params = _random_params(model, tokens)
  # The released checkpoints have one more level in the feed-forward weights.
  layer = params['layer_0']
  mlp = {name: {'w': w} for name, w in layer['mlp'].items()}
  nested = {**params, 'layer_0': {**layer, 'mlp': mlp}}

  wrapper = gm.nn.QuantizationAwareWrapper(
      method=peft.QuantizationMethod.INT4, model=model
  )

  np.testing.assert_array_equal(
      wrapper.apply({'params': nested}, tokens).logits,
      wrapper.apply({'params': params}, tokens).logits,
  )
