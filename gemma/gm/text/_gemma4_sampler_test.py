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

from unittest import mock

from gemma.gm.text import _gemma4_sampler
from gemma.gm.text import _prefill
from gemma.gm.text import _tokenizer
from gemma.gm.vision import _token_utils
import numpy as np
import pytest


class _ReachedPrefill(Exception):
  pass


def _sample(clips, lengths):
  tokenizer = mock.Mock()
  placeholder = _tokenizer.Gemma4Tokenizer.special_tokens.AUDIO_PLACEHOLDER
  tokenizer.encode.return_value = [placeholder] * len(clips)
  sampler = _gemma4_sampler.Gemma4Sampler(
      model=mock.Mock(), params={}, tokenizer=tokenizer
  )
  with mock.patch.object(_prefill, 'prefill', side_effect=_ReachedPrefill) as call:
    with pytest.raises(_ReachedPrefill):
      sampler.sample('audio', audio=clips, audio_lengths=lengths)
  return call.call_args.kwargs


@pytest.mark.parametrize(
    'lengths',
    [[], [16000], [16000, 8000, 1], [16000, 8001], [16001, 8000],
     [-1, 8000], [32000, 16000]],
)
def test_reject_invalid_audio_lengths(lengths):
  with pytest.raises(ValueError, match='audio_lengths'):
    _sample([np.zeros(16000), np.zeros(8000)], lengths)


@pytest.mark.parametrize('lengths,expected', [
    (None, (25, 12)),
    ([0, 8000], (0, 12)),
    ([16000, 8000], (25, 12)),
    ([8000, 4000], (12, 6)),
])
def test_audio_lengths_match_expansion(lengths, expected):
  args = _sample([np.zeros(16000), np.zeros(8000)], lengths)
  assert args['audio_soft_token_counts'] == expected
  assert args['audio'].shape == (1, 2, 16000)
  np.testing.assert_array_equal(args['audio_lengths'], [lengths or [16000, 8000]])
  assert np.count_nonzero(
      np.asarray(args['input'].text) == _token_utils.AUDIO_SOFT_TOKEN_PLACEHOLDER
  ) == sum(expected)


def test_audio_lengths_without_clips():
  with pytest.raises(ValueError, match='audio_lengths'):
    _sample([], [100])
