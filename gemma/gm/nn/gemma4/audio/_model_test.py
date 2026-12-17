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

from gemma.gm.nn.gemma4.audio import _model as audio_model
from gemma.gm.nn.gemma4.audio import _modules as audio_modules
import jax
import jax.numpy as jnp


def test_model_initialization_and_shape():
  # 1. Initialize the model config
  config = audio_modules.ConformerConfig(
      num_layers=2,  # Use fewer layers for faster test
      model_dims=128,
      lm_model_dims=256,
      atten_num_heads=4,
  )
  model = audio_model.AudioTokenizer(config=config)

  # 2. Create a random speech signal
  batch_size = 2
  # 1 second of audio at 16kHz
  num_samples = 16000
  rng = jax.random.PRNGKey(0)
  x_rng, _, init_rng = jax.random.split(rng, 3)

  # Input shape expected by __call__ is [batch_size, 1, num_samples]
  # but it reshapes it internally to that.
  # Actually, the code says:
  # batch_size = x.shape[0]
  # x = x.reshape(batch_size, 1, -1)
  # So we can pass [batch_size, num_samples]
  x = jax.random.normal(x_rng, (batch_size, num_samples))

  # 3. Initialize model parameters
  sequence_lengths = jnp.full((batch_size,), num_samples, dtype=jnp.int32)
  variables = model.init(init_rng, x, sequence_lengths)  # jax.eval_shape...

  # 4. Check the output shape
  output, padding_mask = model.apply(variables, x, sequence_lengths)

  # Gemax_MelFilterbank produces spectrogram with hop_length=160.
  # num_frames = (num_samples + hop_length - 1) // hop_length
  # For 16000 samples, hop 160, it should be 100 frames.
  # SubSamplingBlock reduces seq_len by factor of 4 (two layers with stride 2)
  # expected_seq_len = 100 // 4 = 25.

  expected_seq_len = 25
  expected_shape = (batch_size, expected_seq_len, config.lm_model_dims)

  assert output.shape == expected_shape
  assert padding_mask.shape == (batch_size, expected_seq_len)  # pyrefly: ignore[missing-attribute]
  assert padding_mask.dtype == jnp.bool_  # pyrefly: ignore[missing-attribute]
  assert not jnp.any(jnp.isnan(output))


def test_use_key_scale_toggle_and_missing_config_attr():
  x = jax.random.normal(jax.random.PRNGKey(0), (1, 1600))
  seq_len = jnp.array([1600], dtype=jnp.int32)

  cfg_true = audio_modules.ConformerConfig(
      num_layers=1,
      model_dims=32,
      lm_model_dims=64,
      atten_num_heads=2,
      use_key_scale=True,
  )
  cfg_false = audio_modules.ConformerConfig(
      num_layers=1,
      model_dims=32,
      lm_model_dims=64,
      atten_num_heads=2,
      use_key_scale=False,
  )
  model_true = audio_model.AudioTokenizer(config=cfg_true)
  model_false = audio_model.AudioTokenizer(config=cfg_false)
  variables = model_true.init(jax.random.PRNGKey(1), x, seq_len)

  out_true, _ = model_true.apply(variables, x, seq_len)
  out_false, _ = model_false.apply(variables, x, seq_len)
  assert not jnp.allclose(out_true, out_false)

  class _ConfigWithoutUseKeyScale:

    def __init__(self, base: audio_modules.ConformerConfig):
      for field in base.__dataclass_fields__:
        if field != 'use_key_scale':
          setattr(self, field, getattr(base, field))

  model_default = audio_model.AudioTokenizer(
      config=_ConfigWithoutUseKeyScale(cfg_true)  # pyrefly: ignore[bad-argument-type]
  )
  out_default, _ = model_default.apply(variables, x, seq_len)
  assert jnp.allclose(out_default, out_true)


def test_infer_mask_matches_stft_framing():
  # 30s at 16 kHz unfolds to (480000 - 321) // 160 + 1 = 2998 mel frames.
  mel_frames = 2998
  x = jnp.zeros((11, mel_frames, 128), dtype=jnp.float32)
  lengths = jnp.array(
      [0, 1, 320, 321, 480, 481, 1600, 16000, 16320, 480000, 500000],
      dtype=jnp.int32,
  )
  expected_valid = jnp.array(
      [0, 0, 0, 1, 1, 2, 8, 98, 100, 2998, 2998],
      dtype=jnp.int32,
  )

  mask = audio_model.AudioTokenizer.infer_mask(x, lengths)
  assert mask.shape == (11, mel_frames)
  assert mask.dtype == jnp.bool_
  assert jnp.array_equal(jnp.sum(mask, axis=-1), expected_valid)

  # Backward-compatible 3-arg positional signature produces identical masks.
  compat_mask = audio_model.AudioTokenizer.infer_mask(x, lengths, 480000)
  assert jnp.array_equal(compat_mask, mask)

  empty_mask = audio_model.AudioTokenizer.infer_mask(
      jnp.zeros((2, 0, 128), dtype=jnp.float32),
      jnp.array([0, 320], dtype=jnp.int32),
  )
  assert empty_mask.shape == (2, 0)


def test_audio_tokenizer_padding_mask_independent_of_batch_padding():
  config = audio_modules.ConformerConfig(
      num_layers=1,
      model_dims=32,
      lm_model_dims=64,
      atten_num_heads=2,
  )
  model = audio_model.AudioTokenizer(config=config)
  padded_samples = 32000
  lengths = jnp.array([0, 320, 321, 1600, 16000, 16320, 32000], dtype=jnp.int32)
  waveforms = jax.random.normal(
      jax.random.PRNGKey(0), (len(lengths), padded_samples)
  )
  variables = model.init(jax.random.PRNGKey(1), waveforms, lengths)
  applied: Any = model.apply(variables, waveforms, lengths)
  output, padding_mask = applied

  valid_counts = jnp.sum(~padding_mask, axis=-1)
  assert jnp.array_equal(
      valid_counts, jnp.array([0, 0, 1, 2, 25, 25, 50], dtype=jnp.int32)
  )
  assert jnp.all(
      jnp.where(padding_mask[:, :, jnp.newaxis], output == 0.0, True)
  )

  # Short clip produces the same valid token count whether unpadded or padded.
  unpadded: Any = model.apply(
      variables, waveforms[3:4, :1600], jnp.array([1600], dtype=jnp.int32)
  )
  unpadded_out, unpadded_padding_mask = unpadded
  assert unpadded_out.shape == (1, 2, config.lm_model_dims)
  assert int(jnp.sum(~unpadded_padding_mask)) == 2
