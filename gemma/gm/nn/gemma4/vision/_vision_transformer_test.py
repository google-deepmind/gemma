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

"""Tests for Gemma4 vision transformer."""

from gemma.gm.nn.gemma4.vision import _encoder
from gemma.gm.nn.gemma4.vision import _modules
from gemma.gm.nn.gemma4.vision import _transformer
import jax
import jax.numpy as jnp
import numpy as np
import pytest


def test_vision_block_output_shape():

  batch_size = 3
  seq_len = 16
  d_model = 8

  block = _transformer.VisionBlock(
      d_model=d_model,
      ffw_hidden=d_model * 4,
      num_heads=2,
      num_kv_heads=1,
      key_size=4,
  )

  x = jax.random.uniform(jax.random.PRNGKey(42), [batch_size, seq_len, d_model])
  input_mask = jnp.ones((batch_size, seq_len), dtype=jnp.bool_)
  attn_mask = input_mask[:, :, None] * input_mask[:, None, :]
  positions = jnp.ones((batch_size, seq_len, 2), dtype=jnp.int32)
  params = block.init(jax.random.PRNGKey(42), x, attn_mask, positions)['params']
  output = block.apply({'params': params}, x, attn_mask, positions)[0]

  assert output.shape == (batch_size, seq_len, d_model)


def test_vision_transformer_output_shape():

  batch_size = 3
  seq_len = 16
  d_model = 8

  block = _transformer.VisionTransformer(
      d_model=d_model,
      ffw_hidden=d_model * 4,
      num_heads=2,
      num_layers=1,
  )

  x = jax.random.uniform(jax.random.PRNGKey(42), [batch_size, seq_len, d_model])
  input_mask = jnp.ones((batch_size, seq_len), dtype=jnp.bool_)
  positions = jnp.ones((batch_size, seq_len, 2), dtype=jnp.int32)
  params = block.init(jax.random.PRNGKey(42), x, input_mask, positions)[
      'params'
  ]
  output = block.apply({'params': params}, x, input_mask, positions)

  assert output.shape == (batch_size, seq_len, d_model)  # pyrefly: ignore[missing-attribute]


def test_attention_boolean_mask_ignores_padded_tokens():
  attention = _modules.Attention(
      num_heads=2, num_kv_heads=1, features=8, head_dim=4
  )
  inputs = jax.random.uniform(jax.random.PRNGKey(0), (1, 8, 8))
  mask = jnp.array([[True] * 4 + [False] * 4])
  attn_mask = mask[:, :, None] & mask[:, None, :]
  positions = jnp.ones((1, 8, 2), dtype=jnp.int32)
  params = attention.init(jax.random.PRNGKey(1), inputs, positions, attn_mask)[
      'params'
  ]

  base = np.asarray(
      attention.apply({'params': params}, inputs, positions, attn_mask)
  )
  perturbed = np.asarray(
      attention.apply(
          {'params': params},
          inputs.at[:, 4:, :].add(100.0),
          positions,
          attn_mask,
      )
  )
  np.testing.assert_allclose(base[:, :4], perturbed[:, :4], atol=1e-5)


def test_vision_encoder_rejects_mismatched_pooling_kernel_size():
  encoder = _encoder.VisionEncoder(
      d_model=8,
      num_layers=1,
      num_heads=2,
      ffw_hidden=16,
      output_length=4,
      pooling_kernel_size=3,
  )
  patches = jnp.zeros((1, 144, 16 * 16 * 3))
  positions_xy = jnp.zeros((1, 144, 2), dtype=jnp.int32)
  with pytest.raises(ValueError, match='pooling kernel size'):
    encoder.init(jax.random.PRNGKey(0), patches, positions_xy)


def test_vision_encoder_multiscale_allows_smaller_scale():
  encoder = _encoder.VisionEncoder(
      d_model=8,
      num_layers=1,
      num_heads=2,
      ffw_hidden=16,
      output_length=(4, 16),
      pooling_kernel_size=3,
  )
  width, height = 12, 12
  seq_len = width * height
  patches = jnp.zeros((1, seq_len, 16 * 16 * 3))
  positions_xy = jnp.array(
      [[[i % width, i // width] for i in range(seq_len)]], dtype=jnp.int32
  )
  params = encoder.init(jax.random.PRNGKey(0), patches, positions_xy)['params']
  outputs = encoder.apply({'params': params}, patches, positions_xy)
  assert len(outputs) == 2
  assert outputs[0][0].shape == (1, 4, 8)
  assert outputs[1][0].shape == (1, 16, 8)
