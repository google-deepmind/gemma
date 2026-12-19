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
from gemma.gm.nn.gemma4 import _modules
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


def test_text_only():
  model = gemma4_models.Gemma4_31B(text_only=True)  # pylint: disable=missing-kwoa
  tokens = jnp.ones((BATCH_SIZE, SEQ_LEN), dtype=jnp.int32)
  out, params = _get_output(model, tokens=tokens)
  assert 'vision_encoder' not in params
  assert out.logits.shape == (BATCH_SIZE, SEQ_LEN, model.config.num_embed)


def _tiny_text_config(num_layers: int = 1):
  base = gemma4_models.Gemma4_E2B(tokens='batch.tokens', text_only=True)
  return dataclasses.replace(
      base.config,
      num_embed=32,
      embed_dim=8,
      hidden_dim=16,
      head_dim=4,
      num_heads=2,
      num_kv_heads=1,
      per_layer_input_dim=0,
      attention_types=(base.config.attention_types[0],) * num_layers,
      kv_cache_sharing_config=None,
      vision_encoder=None,
      audio_encoder=None,
  )


def _has_remat_eqn(jaxpr: Any) -> bool:
  for eqn in jaxpr.eqns:
    if 'remat' in eqn.primitive.name or 'checkpoint' in eqn.primitive.name:
      return True
    for value in eqn.params.values():
      sub_jaxpr = getattr(value, 'jaxpr', value)
      if hasattr(sub_jaxpr, 'eqns') and _has_remat_eqn(sub_jaxpr):
        return True
  return False


def test_residual_dropout_is_training_only():
  tiny_config = _tiny_text_config()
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


def test_attention_softmax_dropout_is_training_only():
  attn_no_drop = _modules.Attention(
      num_heads=2,
      num_kv_heads=1,
      features=16,
      key_size=8,
      attn_type=_modules.AttentionType.GLOBAL,
      rope_proportion=1.0,
  )
  attn_with_drop = _modules.Attention(
      num_heads=2,
      num_kv_heads=1,
      features=16,
      key_size=8,
      attn_type=_modules.AttentionType.GLOBAL,
      rope_proportion=1.0,
      dropout_rate=0.5,
  )
  x = jax.random.normal(jax.random.key(0), (1, 4, 16))
  segment_pos = jnp.arange(4)[None, :]
  attn_mask = jnp.ones((1, 4, 4), dtype=jnp.bool_)
  params = attn_with_drop.init(
      jax.random.key(0), x, segment_pos, None, attn_mask
  )['params']

  base_res: Any = attn_no_drop.apply(
      {'params': params}, x, segment_pos, None, attn_mask
  )
  eval_res: Any = attn_with_drop.apply(
      {'params': params}, x, segment_pos, None, attn_mask
  )
  _, base_out = base_res
  _, eval_out = eval_res
  assert bool(jnp.allclose(eval_out, base_out))

  train_a_res: Any = attn_with_drop.apply(
      {'params': params},
      x,
      segment_pos,
      None,
      attn_mask,
      rngs={'dropout': jax.random.key(1)},
  )
  train_b_res: Any = attn_with_drop.apply(
      {'params': params},
      x,
      segment_pos,
      None,
      attn_mask,
      rngs={'dropout': jax.random.key(2)},
  )
  _, train_a = train_a_res
  _, train_b = train_b_res
  assert float(jnp.max(jnp.abs(train_a - eval_out))) > 0.0
  assert float(jnp.max(jnp.abs(train_a - train_b))) > 0.0


def test_remat_blocks_matches_non_remat():
  tiny_config = _tiny_text_config()
  no_remat = gt.Transformer(config=tiny_config)
  with_remat = gt.Transformer(
      config=dataclasses.replace(tiny_config, remat_blocks=True),
  )
  tokens = jnp.ones((1, 4), dtype=jnp.int32)
  params = no_remat.init(jax.random.key(0), tokens=tokens)['params']

  base_out: Any = no_remat.apply({'params': params}, tokens=tokens)
  remat_out: Any = with_remat.apply({'params': params}, tokens=tokens)
  assert bool(jnp.allclose(remat_out.logits, base_out.logits))

  def _loss(model, current_params, rngs=None):
    out: Any = model.apply({'params': current_params}, tokens=tokens, rngs=rngs)
    return jnp.mean(out.logits)

  base_jaxpr = jax.make_jaxpr(
      lambda current_params: _loss(no_remat, current_params)
  )(params)
  remat_jaxpr = jax.make_jaxpr(
      lambda current_params: _loss(with_remat, current_params)
  )(params)
  assert not _has_remat_eqn(base_jaxpr.jaxpr)
  assert _has_remat_eqn(remat_jaxpr.jaxpr)

  base_grads = jax.grad(lambda current_params: _loss(no_remat, current_params))(
      params
  )
  remat_grads = jax.grad(
      lambda current_params: _loss(with_remat, current_params)
  )(params)
  for base_leaf, remat_leaf in zip(
      jax.tree.leaves(base_grads),
      jax.tree.leaves(remat_grads),
      strict=True,
  ):
    assert bool(jnp.allclose(remat_leaf, base_leaf, atol=1e-5))

  with_remat_dropout = gt.Transformer(
      config=dataclasses.replace(
          tiny_config, remat_blocks=True, dropout_rate=0.5
      ),
  )
  dropout_grads = jax.grad(
      lambda current_params: _loss(
          with_remat_dropout,
          current_params,
          rngs={'dropout': jax.random.key(1)},
      )
  )(params)
  assert all(
      bool(jnp.all(jnp.isfinite(leaf)))
      for leaf in jax.tree.leaves(dropout_grads)
  )


def test_run_blocks_partial_layers():
  class _PartialTransformer(gt.Transformer):

    def forward_partial(
        self,
        tokens: jax.Array,
        *,
        num_layers: int | None = None,
        apply_final_norm: bool = True,
    ):
      inputs = self._encode_and_get_inputs(tokens=tokens)
      return self._run_blocks(
          inputs,
          cache=None,
          num_layers=num_layers,
          apply_final_norm=apply_final_norm,
      )

  cfg_3 = _tiny_text_config(num_layers=3)
  cfg_2 = _tiny_text_config(num_layers=2)
  float32 = jnp.dtype(jnp.float32)
  tokens = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)

  partial_model = _PartialTransformer(config=cfg_3, dtype=float32)
  partial_vars = partial_model.init(
      jax.random.key(0),
      tokens,
      num_layers=2,
      apply_final_norm=False,
      method=partial_model.forward_partial,
  )
  assert set(partial_vars['params']) == {'embedder', 'layer_0', 'layer_1'}

  full_3 = gt.Transformer(config=cfg_3, dtype=float32)
  full_params = full_3.init(jax.random.key(0), tokens=tokens)['params']
  full_3_out: Any = full_3.apply(
      {'params': full_params}, tokens=tokens, return_hidden_states=True
  )

  all_out: Any = partial_model.apply(
      {'params': full_params},
      tokens,
      num_layers=3,
      apply_final_norm=True,
      method=partial_model.forward_partial,
  )
  all_hidden, all_cache = all_out
  assert jnp.allclose(all_hidden, full_3_out.hidden_states, atol=1e-5)
  assert set(all_cache) == {'layer_0', 'layer_1', 'layer_2'}

  full_2 = gt.Transformer(config=cfg_2, dtype=float32)
  params_2 = {k: v for k, v in full_params.items() if k != 'layer_2'}
  full_2_out: Any = full_2.apply(
      {'params': params_2}, tokens=tokens, return_hidden_states=True
  )
  two_normed_out: Any = partial_model.apply(
      {'params': full_params},
      tokens,
      num_layers=2,
      apply_final_norm=True,
      method=partial_model.forward_partial,
  )
  two_normed, two_cache = two_normed_out
  assert jnp.allclose(two_normed, full_2_out.hidden_states, atol=1e-5)
  assert set(two_cache) == {'layer_0', 'layer_1'}

  two_raw_out: Any = partial_model.apply(
      {'params': full_params},
      tokens,
      num_layers=2,
      apply_final_norm=False,
      method=partial_model.forward_partial,
  )
  two_raw, _ = two_raw_out
  assert not jnp.allclose(two_raw, two_normed)

  zero_out: Any = partial_model.apply(
      {'params': full_params},
      tokens,
      num_layers=0,
      apply_final_norm=False,
      method=partial_model.forward_partial,
  )
  zero_hidden, zero_cache = zero_out
  assert not zero_cache
  assert zero_hidden.shape == (1, 4, cfg_3.embed_dim)

  for invalid in (-1, 4):
    with pytest.raises(ValueError, match='num_layers'):
      partial_model.apply(
          {'params': full_params},
          tokens,
          num_layers=invalid,
          method=partial_model.forward_partial,
      )
