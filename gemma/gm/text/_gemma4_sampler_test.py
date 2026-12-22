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
from unittest import mock

from gemma import gm
from gemma.gm.nn.gemma4 import _gemma4 as gemma4_models
from gemma.gm.text import _prefill
from gemma.gm.text import _sampler
import jax
import jax.numpy as jnp


def _make_sampler() -> gm.text.Gemma4Sampler:
  """Tiny text-only Gemma 4 model, compatible with `DummyTokenizer`."""
  base = gemma4_models.Gemma4_E2B(text_only=True)  # pylint: disable=missing-kwoa  # pyrefly: ignore[missing-argument]
  config = dataclasses.replace(
      base.config,
      num_embed=14,  # Vocab size of `gm.testing.DummyTokenizer`.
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
  model = dataclasses.replace(base, config=config)
  params = model.init(
      jax.random.PRNGKey(0),
      jnp.zeros((1, 4), dtype=jnp.int32),
  )['params']
  return gm.text.Gemma4Sampler(
      model=model,  # pyrefly: ignore[bad-argument-type]
      params=params,
      tokenizer=gm.testing.DummyTokenizer(),
      cache_length=64,
      max_out_length=8,
      pad_length=None,
  )


def test_sample():
  sampler = _make_sampler()
  out = sampler.sample(['Hello world', 'Hello'], max_new_tokens=3)
  assert isinstance(out, list)
  assert len(out) == 2
  assert all(isinstance(t, str) for t in out)


def test_prompt_length_is_synced_across_hosts():
  sampler = _make_sampler()
  prompt = 'Hello world'
  local_len = len(sampler.tokenizer.encode(prompt, add_bos=True))

  # Simulate another host having a longer prompt: all hosts must pad their
  # prompts to the same length, like `Sampler` does.
  with (
      mock.patch.object(
          _sampler, '_max_across_hosts', side_effect=lambda x: x + 5
      ) as max_across_hosts,
      mock.patch.object(_prefill, 'prefill', wraps=_prefill.prefill) as prefill,
  ):
    sampler.sample([prompt], max_new_tokens=1)

  max_across_hosts.assert_called_once_with(local_len)
  assert prefill.call_args.kwargs['input'].text.shape == (1, local_len + 5)
