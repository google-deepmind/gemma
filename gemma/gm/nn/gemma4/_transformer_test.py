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


def test_vision_bidirectional_mask_multiturn_packed_and_wraparound():
  from gemma.gm.utils import _attention_mask  # pylint: disable=g-import-not-at-top
  from gemma.gm.vision import _token_utils  # pylint: disable=g-import-not-at-top

  class _StubVisionTransformer(gt.Transformer):

    def _merge_mm_embeddings(self, *, tokens, embeddings, images):
      del tokens, images
      return embeddings

    def encode_only(self, *, tokens, images=None, attention_mask=None,
                    positions=None, cache=None):
      return self._encode_and_get_inputs(
          tokens=tokens,
          images=images,
          attention_mask=attention_mask,
          positions=positions,
          cache=cache,
      )

  cfg = dataclasses.replace(
      _tiny_text_config(num_layers=2),
      sliding_window_size=16,
      attention_types=(
          _modules.AttentionType.LOCAL_SLIDING,
          _modules.AttentionType.GLOBAL,
      ),
      use_bidirectional_attention='vision',
  )
  model = _StubVisionTransformer(config=cfg, dtype=jnp.float32)
  dummy_vision = gt.PreprocessedVisionInput(
      patches=jnp.zeros((1, 4, 3), dtype=jnp.float32),
      positions_xy=jnp.zeros((1, 4, 2), dtype=jnp.int32),
      soft_token_counts=(2,),
  )
  params = model.init(jax.random.key(0), tokens=jnp.ones((1, 4), dtype=jnp.int32))['params']
  p = _token_utils.SOFT_TOKEN_PLACEHOLDER

  # 1. Turn 1 equivalence (attention_mask=None, cache=None).
  t1_tokens = jnp.array([[1, p, p, p, 2, 0]], dtype=jnp.int32)
  t1_inputs: Any = model.apply(
      {'params': params},
      tokens=t1_tokens,
      images=dummy_vision,
      method=model.encode_only,
  )
  expected_t1 = _attention_mask.make_causal_bidirectional_attention_mask(
      t1_tokens != 0, bidirectional_mask=(t1_tokens == p)
  )
  assert bool(jnp.array_equal(t1_inputs.sliding_attention_mask, expected_t1))

  # 2. Turn 2+ bucketed prefill with cache_length > L and batched end_index.
  cache_len, seq_len = 16, 6
  cache = model.init_cache(batch_size=2, dtype=jnp.float32, cache_length=cache_len)
  end_indices = jnp.array([4, 6], dtype=jnp.int32)
  for layer_cache in cache.values():
    layer_cache['end_index'] = end_indices
    layer_cache['positions'] = jnp.broadcast_to(
        jnp.arange(cache_len, dtype=jnp.int32)[None, :], (2, cache_len)
    )
  tokens = jnp.array(
      [[1, p, p, p, 2, 0], [3, 4, p, p, 5, 6]], dtype=jnp.int32
  )
  positions = jnp.stack([jnp.arange(seq_len) + 4, jnp.arange(seq_len) + 6])
  attn_mask = jnp.zeros((2, seq_len, cache_len), dtype=jnp.bool_)
  for b, used in enumerate((4, 6)):
    attn_mask = attn_mask.at[b, :, :used].set(True)
    local = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
    local = local & (tokens[b] != 0)[None, :]
    attn_mask = attn_mask.at[b, :, used : used + seq_len].set(local)

  dummy_vision_b2 = gt.PreprocessedVisionInput(
      patches=jnp.zeros((2, 4, 3), dtype=jnp.float32),
      positions_xy=jnp.zeros((2, 4, 2), dtype=jnp.int32),
      soft_token_counts=(2,),
  )
  out: Any = model.apply(
      {'params': params},
      tokens=tokens,
      images=dummy_vision_b2,
      positions=positions,
      cache=cache,
      attention_mask=attn_mask,
      return_last_only=True,
  )
  assert out.logits.shape == (2, cfg.num_embed)
  assert bool(jnp.all(jnp.isfinite(out.logits)))

  t2_inputs: Any = model.apply(
      {'params': params},
      tokens=tokens,
      images=dummy_vision_b2,
      positions=positions,
      cache=cache,
      attention_mask=attn_mask,
      method=model.encode_only,
  )
  sm = t2_inputs.sliding_attention_mask
  assert sm.shape == (2, seq_len, cache_len)
  # Batch 0: image at local [1, 2, 3] -> cache slots [5, 6, 7].
  assert bool(sm[0, 1, 7]) and not bool(sm[0, 0, 5])
  # Batch 1: image at local [2, 3] -> cache slots [8, 9].
  assert bool(sm[1, 2, 9]) and not bool(sm[1, 1, 8])

  # 3. Packed SFT mask (cache=None): preserves document boundaries.
  packed_tokens = jnp.array([[1, p, p, 2, 3, p, p, 4]], dtype=jnp.int32)
  doc_ids = jnp.array([[0, 0, 0, 0, 1, 1, 1, 1]])
  packed_mask = jnp.tril(jnp.ones((8, 8), dtype=jnp.bool_))[None, :, :] & (
      doc_ids[:, :, None] == doc_ids[:, None, :]
  )
  sft_inputs: Any = model.apply(
      {'params': params},
      tokens=packed_tokens,
      images=dummy_vision,
      attention_mask=packed_mask,
      cache=None,
      method=model.encode_only,
  )
  sm_sft = sft_inputs.sliding_attention_mask
  assert not bool(jnp.any(sm_sft[0, 4:, :4]))
  assert bool(sm_sft[0, 1, 2]) and bool(sm_sft[0, 5, 6])

  # 4. Ring-buffer wraparound (end_index + L > cache_len).
  wrap_cache = model.init_cache(batch_size=1, dtype=jnp.float32, cache_length=8)
  for layer_cache in wrap_cache.values():
    layer_cache['end_index'] = jnp.array([6], dtype=jnp.int32)
  wrap_tokens = jnp.array([[1, p, p, 2]], dtype=jnp.int32)
  slots = jnp.array([6, 7, 0, 1])
  wrap_mask = jnp.zeros((1, 4, 8), dtype=jnp.bool_)
  for q in range(4):
    for k in range(q + 1):
      wrap_mask = wrap_mask.at[0, q, slots[k]].set(True)
  wrap_inputs: Any = model.apply(
      {'params': params},
      tokens=wrap_tokens,
      images=dummy_vision,
      attention_mask=wrap_mask,
      cache=wrap_cache,
      method=model.encode_only,
  )
  sm_wrap = wrap_inputs.sliding_attention_mask
  assert bool(sm_wrap[0, 1, 0]) and not bool(sm_wrap[0, 0, 7])
