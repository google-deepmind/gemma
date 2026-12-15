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

import dataclasses
from typing import Any

from gemma.gm.nn.gemma4 import _gemma4 as gemma4_models
from gemma.gm.nn.gemma4 import _transformer as gt
import jax
import jax.numpy as jnp
import pytest


BATCH_SIZE = 4
SEQ_LEN = 16


def _get_output(
    model: gt.Transformer, **kwargs
) -> tuple[gt.Output, Any]:

  def init_fn(**kwargs):
    out, params = model.init_with_output(jax.random.key(0), **kwargs)
    return out, params['params']

  return jax.eval_shape(init_fn, **kwargs)


@pytest.mark.parametrize(
    'model_cls',
    [
        gemma4_models.Gemma4_E2B,
        gemma4_models.Gemma4_E4B,
        gemma4_models.Gemma4_31B,
    ],
)
def test_transformer(model_cls: type[gt.Transformer]):
  model = model_cls()  # pylint: disable=missing-kwoa  # pyrefly: ignore[missing-argument]
  tokens = jnp.ones((BATCH_SIZE, SEQ_LEN), dtype=jnp.int32)
  out, _ = _get_output(model, tokens=tokens)
  assert out.logits.shape == (BATCH_SIZE, SEQ_LEN, model.config.num_embed)


def _full_drop_loss(
    model: gt.Transformer, current_params: Any, tokens: jax.Array
) -> jax.Array:
  """Returns summed logits under dropout RNG for finite-gradient checks."""
  dropped_out: Any = model.apply(
      {'params': current_params},
      tokens=tokens,
      rngs={'dropout': jax.random.key(3)},
  )
  return jnp.sum(dropped_out.logits)


def test_text_only():
  model = gemma4_models.Gemma4_31B(text_only=True)  # pylint: disable=missing-kwoa
  tokens = jnp.ones((BATCH_SIZE, SEQ_LEN), dtype=jnp.int32)
  out, params = _get_output(model, tokens=tokens)
  assert 'vision_encoder' not in params
  assert out.logits.shape == (BATCH_SIZE, SEQ_LEN, model.config.num_embed)


def test_residual_dropout_is_training_only():
  base = gemma4_models.Gemma4_E2B(tokens='batch.tokens', text_only=True)
  tiny_config = dataclasses.replace(
      base.config,
      num_embed=32,
      embed_dim=8,
      hidden_dim=16,
      head_dim=4,
      num_heads=2,
      num_kv_heads=1,
      per_layer_input_dim=0,
      attention_types=(base.config.attention_types[0],),
      kv_cache_sharing_config=None,
      vision_encoder=None,
      audio_encoder=None,
  )
  no_drop = gt.Transformer(config=tiny_config)
  with_drop = gt.Transformer(
      config=dataclasses.replace(tiny_config, dropout_rate=0.5),
  )
  tokens = jnp.ones((1, 4), dtype=jnp.int32)
  params = with_drop.init(jax.random.key(0), tokens=tokens)['params']
  base_out: Any = no_drop.apply({'params': params}, tokens=tokens)
  eval_out: Any = with_drop.apply({'params': params}, tokens=tokens)
  assert bool(jnp.allclose(eval_out.logits, base_out.logits))

  train_a: Any = with_drop.apply(
      {'params': params}, tokens=tokens, rngs={'dropout': jax.random.key(1)}
  )
  train_b: Any = with_drop.apply(
      {'params': params}, tokens=tokens, rngs={'dropout': jax.random.key(2)}
  )
  assert float(jnp.max(jnp.abs(train_a.logits - eval_out.logits))) > 0.0
  assert float(jnp.max(jnp.abs(train_a.logits - train_b.logits))) > 0.0
  full_drop = gt.Transformer(
      config=dataclasses.replace(tiny_config, dropout_rate=1.0),
  )
  loss_grad = jax.grad(
      lambda current_params: _full_drop_loss(full_drop, current_params, tokens)
  )
  assert bool(
      all(
          jnp.all(jnp.isfinite(leaf))
          for leaf in jax.tree.leaves(loss_grad(params))
      )
  )
  with pytest.raises(ValueError, match='dropout_rate'):
    gt.Transformer(
        config=dataclasses.replace(tiny_config, dropout_rate=1.5),
    ).apply({'params': params}, tokens=tokens)


def test_remat_blocks_matches_non_remat():
  base = gemma4_models.Gemma4_E2B(tokens='batch.tokens', text_only=True)
  tiny_config = dataclasses.replace(
      base.config,
      num_embed=32,
      embed_dim=8,
      hidden_dim=16,
      head_dim=4,
      num_heads=2,
      num_kv_heads=1,
      per_layer_input_dim=0,
      attention_types=(base.config.attention_types[0],),
      kv_cache_sharing_config=None,
      vision_encoder=None,
      audio_encoder=None,
  )
  no_remat = gt.Transformer(config=tiny_config)
  with_remat = gt.Transformer(
      config=dataclasses.replace(tiny_config, remat_blocks=True),
  )
  tokens = jnp.ones((1, 4), dtype=jnp.int32)
  params = no_remat.init(jax.random.key(0), tokens=tokens)['params']
  base_out: Any = no_remat.apply({'params': params}, tokens=tokens)
  remat_out: Any = with_remat.apply({'params': params}, tokens=tokens)
  assert bool(jnp.allclose(remat_out.logits, base_out.logits))
