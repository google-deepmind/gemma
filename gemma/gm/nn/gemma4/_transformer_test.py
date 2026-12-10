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

from typing import Any

from gemma.gm.nn.gemma4 import _config
from gemma.gm.nn.gemma4 import _gemma4 as gemma4_models
from gemma.gm.nn.gemma4 import _modules
from gemma.gm.nn.gemma4 import _transformer as gt
from gemma.gm.nn.gemma4.vision import _encoder
from gemma.gm.nn.gemma4.vision import _preprocessing
from gemma.gm.text import _tokenizer
from gemma.gm.vision import _token_utils
import jax
import jax.numpy as jnp
import numpy as np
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


def test_logits_aligned_with_image_tokens():
  model = gt.Transformer(  # pylint: disable=unexpected-keyword-arg
      config=_config.TransformerConfig(
          num_embed=262144,
          embed_dim=16,
          hidden_dim=32,
          num_heads=2,
          head_dim=8,
          num_kv_heads=1,
          final_logit_softcap=None,
          use_post_attn_norm=False,
          use_post_ffw_norm=False,
          attention_types=(_modules.AttentionType.GLOBAL,),
          global_rope_proportion=1.0,
          local_rope_proportion=1.0,
          vision_encoder=_encoder.VisionEncoder(
              d_model=16,
              num_layers=1,
              num_heads=2,
              ffw_hidden=32,
              patch_size=4,
              output_length=4,
              pos_emb_shape_yx=(64, 2),
              pooling_kernel_size=2,
          ),
      ),
      tokens='tokens',
      dtype=jnp.float32,
  )

  image = np.random.RandomState(0).randint(0, 256, (8, 8, 3), dtype=np.uint8)
  patches, positions_xy, soft_token_counts = (
      _preprocessing.preprocess_and_patchify(
          [image], patch_size=4, max_soft_tokens=4, pooling_kernel_size=2
      )
  )
  images = gt.PreprocessedVisionInput(
      patches=jnp.reshape(patches, (1, -1, patches.shape[-1])),
      positions_xy=jnp.reshape(positions_xy, (1, -1, positions_xy.shape[-1])),
      soft_token_counts=tuple(soft_token_counts),
  )
  image_placeholder = _tokenizer.Gemma4Tokenizer.special_tokens.IMAGE_PLACEHOLDER
  tokens = jnp.asarray(
      _token_utils.add_variable_extra_tokens_for_images(
          np.array([[2, 10, image_placeholder, 11, 12, 13]]),
          soft_token_counts=list(soft_token_counts),
      )
  )

  params = model.init(jax.random.key(0), tokens=tokens, images=images)
  out = model.apply(params, tokens=tokens, images=images)
  last = model.apply(
      params, tokens=tokens, images=images, return_last_only=True
  )

  assert out.logits.shape == (*tokens.shape, model.config.num_embed)
  assert np.isfinite(out.logits).all()
  np.testing.assert_allclose(
      out.logits[:, -1], last.logits, rtol=1e-5, atol=1e-5
  )
