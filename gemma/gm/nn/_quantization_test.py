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

"""Tests for `peft.quantize` + `gm.nn.IntWrapper` on Gemma models."""

import dataclasses

from gemma import gm
from gemma import peft
from gemma.gm.nn import _modules
from gemma.gm.nn import config as config_lib
import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _small_config(
    *,
    num_heads: int,
    num_kv_heads: int,
    transpose_gating_einsum: bool,
) -> config_lib.TransformerConfig:
  return dataclasses.replace(
      gm.nn.Gemma2_2B.config,
      num_embed=13,
      embed_dim=32,
      hidden_dim=64,
      num_heads=num_heads,
      num_kv_heads=num_kv_heads,
      head_dim=16,
      attention_types=(
          _modules.AttentionType.LOCAL_SLIDING,
          _modules.AttentionType.GLOBAL,
      ),
      sliding_window_size=4,
      transpose_gating_einsum=transpose_gating_einsum,
  )


@pytest.mark.parametrize(
    'num_heads, num_kv_heads, transpose_gating_einsum',
    [
        (4, 2, False),  # Gemma2_2B layout.
        (4, 2, True),  # Gemma2_9B, Gemma3 layout.
        (4, 1, True),  # Gemma3_1B layout.
        (4, 4, True),  # Fused `qkv_einsum` (`num_heads == num_kv_heads`).
    ],
)
@pytest.mark.parametrize(
    'method, dtype, atol',
    [
        (peft.QuantizationMethod.INT8, jnp.int8, 5e-3),
        (peft.QuantizationMethod.INT4, jnp.int4, 5e-2),
    ],
)
def test_int_wrapper_matches_float_model(
    num_heads, num_kv_heads, transpose_gating_einsum, method, dtype, atol
):
  config = _small_config(
      num_heads=num_heads,
      num_kv_heads=num_kv_heads,
      transpose_gating_einsum=transpose_gating_einsum,
  )

  class _Model(gm.nn.Transformer):
    pass

  model = _Model(config=config, dtype=jnp.float32)
  tokens = jnp.asarray([[2, 5, 6, 7, 8, 9]])
  params = model.init(jax.random.PRNGKey(0), tokens)['params']
  expected = model.apply({'params': params}, tokens).logits

  params_q = peft.quantize(params, method=method)
  model_q = gm.nn.IntWrapper(
      model=_Model(config=config, dtype=jnp.float32),
      dtype=dtype,
  )
  logits = model_q.apply({'params': params_q}, tokens).logits

  np.testing.assert_allclose(logits, expected, atol=atol)
