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

"""Tests for the data tasks."""

import copy

from gemma import gm
import numpy as np


class _FakeTokenizer:
  """Minimal hermetic tokenizer: one token id per whitespace-separated word."""

  def encode(self, text: str, *, add_bos: bool = False) -> list[int]:
    ids = [3 + len(word) for word in text.split()]
    if add_bos:
      ids.insert(0, 2)
    return ids


def _make_contrastive_task(**kwargs) -> gm.data.ContrastiveTask:
  return gm.data.ContrastiveTask(
      in_prompt='prompt',
      in_chosen='chosen',
      in_rejected='rejected',
      out_tokens='tokens',
      out_targets='targets',
      out_mask='mask',
      tokenizer=_FakeTokenizer(),  # pyrefly: ignore[bad-argument-type]
      max_length=32,
      **kwargs,
  )


def _make_contrastive_element() -> dict[str, str]:
  return {
      'prompt': 'How much are 2+2 ?',
      'chosen': 'Yes, this is 4.',
      'rejected': 'Of course, 2+2 is 42.',
  }


def test_contrastive_task_does_not_mutate_input():
  task = _make_contrastive_task()
  element = _make_contrastive_element()
  original = copy.deepcopy(element)

  out = task.map(element)

  # The input `dict` is left untouched.
  assert element == original
  # The output only contains the new fields (inputs are dropped by default).
  assert set(out) == {'tokens', 'targets', 'mask'}
  assert out['tokens'].shape == (2, 32)
  assert out['targets'].shape == (2, 32)
  assert out['mask'].shape == (2, 32)


def test_contrastive_task_can_map_same_element_twice():
  # Data sources that cache examples may yield the same `dict` object multiple
  # times (e.g. across epochs).
  task = _make_contrastive_task()
  element = _make_contrastive_element()

  out1 = task.map(element)
  out2 = task.map(element)

  np.testing.assert_array_equal(out1['tokens'], out2['tokens'])
  np.testing.assert_array_equal(out1['targets'], out2['targets'])
  np.testing.assert_array_equal(out1['mask'], out2['mask'])


def test_contrastive_task_keep_inputs():
  task = _make_contrastive_task(drop_inputs=False)
  element = _make_contrastive_element()

  out = task.map(element)

  assert set(out) == {
      'prompt',
      'chosen',
      'rejected',
      'tokens',
      'targets',
      'mask',
  }
  # Output fields are not written back into the input.
  assert set(element) == {'prompt', 'chosen', 'rejected'}
