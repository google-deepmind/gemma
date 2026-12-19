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
from unittest import mock

from gemma import gm
from gemma.gm.text import _chat_sampler
import jax
import jax.numpy as jnp
import numpy as np

_TOOL_CALL = '<|tool_call>call:get_weather{}<tool_call|><|tool_response>'


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FakeToolHandler(gm.tools.ToolHandlerBase):
  """Answers `_TOOL_CALL` with a canned response, without calling any tool."""

  def _tools(self):
    return []

  def _call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
    raise AssertionError('Not used: maybe_execute_tool is overridden.')

  def maybe_execute_tool(self, model_output: str) -> list[str] | None:
    if model_output == _TOOL_CALL:
      return ['{"temp": 21}']
    return None


def _make_tool_sampler():
  model = gm.testing.DummyGemma()
  params = model.init(
      jax.random.PRNGKey(0),
      jnp.zeros((5,), dtype=jnp.int32),
  )['params']
  return gm.text.ToolSampler(
      model=model,  # pyrefly: ignore[bad-argument-type]
      params=params,
      tokenizer=gm.testing.DummyTokenizer(),
      tool_handler=_FakeToolHandler(),
  )


def test_tool_sampler_forwards_audio_and_sharding():
  sampler = _make_tool_sampler()

  audio = [np.zeros((16,), dtype=np.float32)]
  sharding = object()
  with mock.patch.object(
      _chat_sampler.ChatSampler, 'chat', autospec=True, return_value='Hi'
  ) as chat:
    out = sampler.chat(
        'Hello',
        audio=audio,
        audio_lengths=[16],
        sharding=sharding,
    )

  assert out == 'Hi'
  kwargs = chat.call_args.kwargs
  assert kwargs['audio'] is audio
  assert kwargs['audio_lengths'] == [16]
  assert kwargs['sharding'] is sharding


def test_tool_sampler_tool_response_turn_keeps_limits():
  sampler = _make_tool_sampler()

  sharding = object()
  with mock.patch.object(
      _chat_sampler.ChatSampler,
      'chat',
      autospec=True,
      side_effect=[_TOOL_CALL, 'It is 21C.'],
  ) as chat:
    out = sampler.chat(
        'Weather in Paris?',
        max_new_tokens=7,
        sharding=sharding,
    )

  assert out == 'It is 21C.'
  assert chat.call_count == 2
  # The turn that feeds the tool response back to the model must use the
  # same token budget and sharding as the first turn.
  follow_up = chat.call_args_list[1].kwargs
  assert follow_up['max_new_tokens'] == 7
  assert follow_up['sharding'] is sharding
