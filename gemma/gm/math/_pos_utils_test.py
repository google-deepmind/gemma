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

"""Tests for position utilities."""

from gemma.gm.math import _pos_utils
import jax.numpy as jnp # type: ignore
import numpy as np
import pytest


@pytest.mark.parametrize(
    'input_mask, expected',
    [
        ([True, True, True, True], [0, 1, 2, 3]),
        ([False, False, False], [0, 0, 0]),
        ([True, True, False, False], [0, 1, 1, 1]),
        ([False, False, True, True], [0, 0, 0, 1]),
        ([False, True, False, True, True], [0, 0, 0, 1, 2]),
        ([True], [0]),
        ([False], [0]),
        ([], []),
    ],
)
def test_build_positions_from_mask_1d(input_mask, expected):
  mask = jnp.array(input_mask, dtype=jnp.bool_)
  positions = _pos_utils.build_positions_from_mask(mask) # type: ignore
  assert positions.shape == mask.shape
  np.testing.assert_array_equal(positions, expected)


def test_build_positions_from_mask_batched():
  mask = jnp.array(
      [
          [True, True, True, False],
          [False, False, True, True],
          [False, True, False, True],
          [False, False, False, False],
      ],
      dtype=jnp.bool_,
  )
  expected = jnp.array(
      [
          [0, 1, 2, 2],
          [0, 0, 0, 1],
          [0, 0, 0, 1],
          [0, 0, 0, 0],
      ],
      dtype=jnp.int32,
  )
  positions = _pos_utils.build_positions_from_mask(mask) # type: ignore
  assert positions.shape == mask.shape
  np.testing.assert_array_equal(positions, expected)
