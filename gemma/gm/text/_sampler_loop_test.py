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

from gemma.gm.text import _sampler_loop
import jax
import jax.numpy as jnp
import numpy as np


def _make_state(
    *,
    step: int,
    init_cache_length: int,
    full_attention_mask,
) -> _sampler_loop.SamplingState:
  batch_size = len(full_attention_mask)
  return _sampler_loop.SamplingState(
      step=jnp.asarray(step),
      done=jnp.zeros((batch_size,), dtype=jnp.bool_),
      last_token=jnp.zeros((batch_size,), dtype=jnp.int32),
      last_token_pos=jnp.zeros((batch_size,), dtype=jnp.int32),
      predicted_tokens=jnp.zeros((batch_size, 4), dtype=jnp.int32),
      cache={},
      rng=jax.random.PRNGKey(0),
      init_cache_length=jnp.asarray(init_cache_length),
      full_attention_mask=jnp.asarray(full_attention_mask, dtype=jnp.bool_),
  )


def test_used_cache_length():
  state = _make_state(
      step=2,
      init_cache_length=5,
      full_attention_mask=[[True] * 12],
  )
  assert state.used_cache_length == 7


def test_attention_mask_for_step():
  # Same example as in the `attention_mask_for_step` docstring.
  state = _make_state(
      step=2,
      init_cache_length=5,
      full_attention_mask=[[1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1]],
  )
  # The token of the current step is written at index
  # `used_cache_length == 7`, and can attend to itself.
  np.testing.assert_array_equal(
      state.attention_mask_for_step,
      [[1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0]],
  )


def test_attention_mask_for_step_first_step():
  state = _make_state(
      step=0,
      init_cache_length=3,
      full_attention_mask=[
          [1, 1, 1, 1, 1, 1],
          [0, 1, 1, 1, 1, 1],  # Left-padded prompt.
      ],
  )
  np.testing.assert_array_equal(
      state.attention_mask_for_step,
      [
          [1, 1, 1, 1, 0, 0],
          [0, 1, 1, 1, 0, 0],
      ],
  )


def test_mask_tokens_after_end_tokens():
  tokens = jnp.asarray([
      [5, 6, 1, 7, 8],  # End token in the middle.
      [5, 6, 7, 8, 9],  # No end token.
      [1, 5, 6, 7, 8],  # End token first.
      [5, 1, 1, 6, 7],  # Repeated end token.
  ])
  out = _sampler_loop._mask_tokens_after_end_tokens(tokens, end_tokens=(1,))
  # The end token itself is kept, everything after it is set to padding (0).
  np.testing.assert_array_equal(
      out,
      [
          [5, 6, 1, 0, 0],
          [5, 6, 7, 8, 9],
          [1, 0, 0, 0, 0],
          [5, 1, 0, 0, 0],
      ],
  )


def test_mask_tokens_after_end_tokens_multiple_end_tokens():
  tokens = jnp.asarray([
      [5, 2, 6, 1, 7],
      [5, 6, 1, 2, 7],
  ])
  out = _sampler_loop._mask_tokens_after_end_tokens(tokens, end_tokens=(1, 2))
  # Masking starts after whichever end token comes first.
  np.testing.assert_array_equal(
      out,
      [
          [5, 2, 0, 0, 0],
          [5, 6, 1, 0, 0],
      ],
  )


def test_mask_full_attention_mask_prefix_for_next_turn():
  full_attention_mask = jnp.asarray(
      [
          [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
          [1, 0, 1, 1, 1, 1, 1, 1, 1, 1],  # Padding inside the prefix.
      ],
      dtype=jnp.bool_,
  )
  predicted_tokens = jnp.asarray([
      [5, 1, 0, 0],  # 2 tokens predicted (including the end token).
      [5, 6, 7, 8],  # 4 tokens predicted.
  ])
  out = _sampler_loop._mask_full_attention_mask_prefix_for_next_turn(
      full_attention_mask=full_attention_mask,
      predicted_tokens=predicted_tokens,
      init_cache_length=jnp.asarray(3),
  )
  # Kept length is `init_cache_length + 1 + num_predicted_tokens`.
  # Padding already masked in the prefix stays masked.
  np.testing.assert_array_equal(
      out,
      [
          [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
          [1, 0, 1, 1, 1, 1, 1, 1, 0, 0],
      ],
  )
