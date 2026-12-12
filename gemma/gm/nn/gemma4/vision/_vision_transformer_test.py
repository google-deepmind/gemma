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

from gemma.gm.nn.gemma4.vision import _modules
from gemma.gm.nn.gemma4.vision import _transformer
import jax
import jax.numpy as jnp
import numpy as np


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


def _set_norm_scales_to_ones(
    path: tuple[object, ...], leaf: jax.Array
) -> jax.Array:
  if path and isinstance(path[-1], jax.tree_util.DictKey):
    if path[-1].key == 'scale':
      return jnp.ones_like(leaf)
  return leaf


def test_vision_transformer_boolean_mask_ignores_padded_tokens() -> None:
  batch_size = 2
  seq_len = 8
  valid_len = 4
  d_model = 8
  transformer = _transformer.VisionTransformer(
      d_model=d_model,
      ffw_hidden=d_model * 4,
      num_heads=2,
      num_layers=2,
  )
  inputs = jax.random.uniform(
      jax.random.PRNGKey(0), (batch_size, seq_len, d_model)
  )
  perturbed_inputs = inputs.at[:, valid_len:, :].add(100.0)
  input_mask = jnp.array(
      [[True] * valid_len + [False] * (seq_len - valid_len)] * batch_size
  )
  positions = jnp.ones((batch_size, seq_len, 2), dtype=jnp.int32)
  params = transformer.init(
      jax.random.PRNGKey(1), inputs, input_mask, positions
  )['params']
  # Vision RMSNorm initializes scale to 0; use 1s so attention contributes.
  params = jax.tree_util.tree_map_with_path(_set_norm_scales_to_ones, params)

  base_output = np.asarray(
      transformer.apply({'params': params}, inputs, input_mask, positions)
  )
  perturbed_output = np.asarray(
      transformer.apply(
          {'params': params}, perturbed_inputs, input_mask, positions
      )
  )
  unmasked_output = np.asarray(
      transformer.apply(
          {'params': params},
          perturbed_inputs,
          jnp.ones_like(input_mask),
          positions,
      )
  )
  assert np.all(np.isfinite(base_output))
  assert np.all(np.isfinite(perturbed_output))
  np.testing.assert_allclose(
      base_output[:, :valid_len, :],
      perturbed_output[:, :valid_len, :],
      atol=1e-5,
      rtol=1e-5,
  )
  assert not np.allclose(
      base_output[:, :valid_len, :],
      unmasked_output[:, :valid_len, :],
      atol=1e-3,
  )


def test_vision_attention_float_mask_preserves_additive_behavior() -> None:
  batch_size = 2
  seq_len = 8
  valid_len = 4
  d_model = 8
  attention = _modules.Attention(
      num_heads=2,
      num_kv_heads=1,
      features=d_model,
      head_dim=4,
  )
  inputs = jax.random.uniform(
      jax.random.PRNGKey(2), (batch_size, seq_len, d_model)
  )
  perturbed_inputs = inputs.at[:, valid_len:, :].add(100.0)
  token_mask = jnp.array(
      [[True] * valid_len + [False] * (seq_len - valid_len)] * batch_size
  )
  bool_attn_mask = token_mask[:, :, None] & token_mask[:, None, :]
  float_attn_mask = jnp.where(bool_attn_mask, 0.0, -1e9)
  positions = jnp.ones((batch_size, seq_len, 2), dtype=jnp.int32)
  params = attention.init(
      jax.random.PRNGKey(3), inputs, positions, float_attn_mask
  )['params']

  base_output = np.asarray(
      attention.apply({'params': params}, inputs, positions, float_attn_mask)
  )
  perturbed_output = np.asarray(
      attention.apply(
          {'params': params}, perturbed_inputs, positions, float_attn_mask
      )
  )
  unmasked_output = np.asarray(
      attention.apply(
          {'params': params},
          perturbed_inputs,
          positions,
          jnp.zeros_like(float_attn_mask),
      )
  )
  assert np.all(np.isfinite(base_output))
  np.testing.assert_allclose(
      base_output[:, :valid_len, :],
      perturbed_output[:, :valid_len, :],
      atol=1e-5,
      rtol=1e-5,
  )
  assert not np.allclose(
      base_output[:, :valid_len, :],
      unmasked_output[:, :valid_len, :],
      atol=1e-3,
  )
