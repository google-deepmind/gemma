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


@pytest.mark.parametrize('nested', [False, True])
def test_gemma4_model_is_quantized(nested):
  config = dataclasses.replace(
      gm.nn.Gemma4_E2B.config,
      num_embed=13,
      embed_dim=32,
      hidden_dim=64,
      num_heads=2,
      num_kv_heads=1,
      head_dim=16,
      per_layer_input_dim=8,
      attention_types=gm.nn.Gemma4_E2B.config.attention_types[:1],
      kv_cache_sharing_config=None,
      vision_encoder=None,
      audio_encoder=None,
  )
  model = gm.nn.Gemma4_E2B(config=config, dtype=jnp.float32)
  tokens = jnp.asarray([[2, 5, 6, 7]])
  params = model.init(jax.random.key(0), tokens)['params']
  if nested:  # Layout of the released checkpoints.
    mlp = params['layer_0']['mlp']
    params['layer_0']['mlp'] = {name: {'w': w} for name, w in mlp.items()}
  logits = model.apply({'params': params}, tokens).logits

  wrapper = gm.nn.QuantizationAwareWrapper(
      method=peft.QuantizationMethod.INT4, model=model
  )
  output = wrapper.apply({'params': params}, tokens).logits

  assert not np.allclose(output, logits, atol=1e-4)
