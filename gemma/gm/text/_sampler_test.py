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
from gemma.gm.text import _sampler
from gemma.gm.text import _sampler_loop
import jax
import jax.numpy as jnp
import numpy as np


def test_end_tokens_mask():
  tokens = jnp.array([
      [1, 2, 3, 10, 4, 5],
      [1, 2, 3, 3, 4, 5],
      [1, 2, 11, 3, 10, 5],
  ])
  expected = jnp.array(
      [
          [1, 2, 3, 10, 0, 0],
          [1, 2, 3, 3, 4, 5],
          [1, 2, 11, 0, 0, 0],
      ],
  )
  out = _sampler_loop._mask_tokens_after_end_tokens(tokens, end_tokens=(10, 11))
  np.testing.assert_array_equal(out, expected)


def test_sampler():
  model = gm.testing.DummyGemma()
  params = model.init(
      jax.random.PRNGKey(0),
      jnp.zeros((5,), dtype=jnp.int32),
  )
  params = params['params']
  tokenizer = gm.testing.DummyTokenizer()
  sampler = gm.text.Sampler(
      model=model,  # pyrefly: ignore[bad-argument-type]
      params=params,
      tokenizer=tokenizer,
      cache_length=128,
      max_out_length=128,
      pad_length=None,
  )
  sampler.sample('Hello world')


def test_chat_sampler_gemma4_dispatch():
  """Tests that _sample() dispatches to gemma4_sampler when _is_gemma4 is True.

  Uses mocks to verify the dispatch logic without requiring a full Gemma4
  model. This catches regressions in the _sample() method that could break
  the Gemma4 path.
  """
  model = gm.testing.DummyGemma()
  params = model.init(
      jax.random.PRNGKey(0),
      jnp.zeros((5,), dtype=jnp.int32),
  )
  params = params['params']
  tokenizer = gm.testing.DummyTokenizer()
  chat_sampler = gm.text.ChatSampler(
      model=model,  # pyrefly: ignore[bad-argument-type]
      params=params,
      tokenizer=tokenizer,
      cache_length=128,
      max_out_length=128,
  )

  # Force the Gemma4 dispatch path.
  mock_sample = mock.MagicMock(
      return_value=_sampler.SamplerOutput(
          text='mock output',
          state=mock.MagicMock(),
      )
  )
  with mock.patch.object(
      type(chat_sampler),
      '_is_gemma4',
      new_callable=lambda: property(lambda self: True),
  ):
    with mock.patch.object(
        type(chat_sampler),
        'gemma4_sampler',
        new_callable=lambda: property(
            lambda self: mock.MagicMock(sample=mock_sample)
        ),
    ):
      output = chat_sampler.chat('Hello world')
      assert isinstance(output, str)
  # Verify gemma4_sampler.sample was called (not sampler.sample).
  mock_sample.assert_called_once()


def test_chat_sampler_non_gemma4_dispatch():
  """Tests that _sample() dispatches to sampler when _is_gemma4 is False.

  Uses mocks to verify the dispatch logic without exercising the full sampling
  pipeline (which is already covered by test_sampler). This catches regressions
  in _sample() that could break the non-Gemma4 dispatch path.
  """
  model = gm.testing.DummyGemma()
  params = model.init(
      jax.random.PRNGKey(0),
      jnp.zeros((5,), dtype=jnp.int32),
  )
  params = params['params']
  tokenizer = gm.testing.DummyTokenizer()
  chat_sampler = gm.text.ChatSampler(
      model=model,  # pyrefly: ignore[bad-argument-type]
      params=params,
      tokenizer=tokenizer,
      cache_length=128,
      max_out_length=128,
  )

  assert not chat_sampler._is_gemma4  # Confirm non-Gemma4 dispatch path.

  mock_sample = mock.MagicMock(
      return_value=_sampler.SamplerOutput(
          text='mock output',
          state=mock.MagicMock(),
      )
  )
  with mock.patch.object(
      type(chat_sampler),
      'sampler',
      new_callable=lambda: property(
          lambda self: mock.MagicMock(sample=mock_sample)
      ),
  ):
    output = chat_sampler.chat('Hello world')
    assert isinstance(output, str)
  # Verify sampler.sample was called (not gemma4_sampler.sample).
  mock_sample.assert_called_once()


_STOP_TOKEN = 10  # `My` in `gm.testing.DummyTokenizer`.


class _LastTokenModel(gm.testing.DummyGemma):
  """Dummy model whose next token only depends on the last input token.

  Token `!` (id 9) predicts the stop token, every other token predicts `hello`
  (id 5). This makes it easy to build a batch where one sequence finishes long
  before the other.
  """

  def __call__(self, tokens, **kwargs):  # pylint: disable=arguments-differ
    out = super().__call__(tokens, **kwargs)
    next_token = jnp.where(tokens == 9, _STOP_TOKEN, 5)
    logits = jax.nn.one_hot(next_token, 14) * 100.0
    if kwargs.get('return_last_only'):
      logits = logits[:, -1]
    return dataclasses.replace(out, logits=logits)


def test_batched_stream_stops_finished_sequences():
  model = _LastTokenModel()
  params = model.init(
      jax.random.PRNGKey(0),
      jnp.zeros((5,), dtype=jnp.int32),
  )['params']
  sampler = gm.text.Sampler(
      model=model,  # pyrefly: ignore[bad-argument-type]
      params=params,
      tokenizer=gm.testing.DummyTokenizer(),
      stop_tokens=[_STOP_TOKEN],
      cache_length=64,
      max_out_length=8,
      pad_length=None,
  )
  # The first prompt ends with `!`, so it is done after one token. The second
  # prompt never predicts the stop token.
  prompts = ['Hello there !', 'Hello world']

  expected = sampler.sample(prompts, max_new_tokens=4, return_state=True)
  outputs = list(
      sampler.sample(prompts, max_new_tokens=4, stream=True, return_state=True)
  )
  assert len(outputs) == 4

  # Once a sequence has produced its stop token, the stream must not emit any
  # more tokens for it.
  assert [o.text[0] for o in outputs] == ['My', '<pad>', '<pad>', '<pad>']
  assert [o.text[1] for o in outputs] == ['hello'] * 4

  # The final streamed state matches the non-streaming one, so it can be
  # passed as `last_state` for the next turn.
  final = outputs[-1].state
  np.testing.assert_array_equal(
      final.predicted_tokens, expected.state.predicted_tokens
  )
  np.testing.assert_array_equal(
      final.full_attention_mask, expected.state.full_attention_mask
  )
