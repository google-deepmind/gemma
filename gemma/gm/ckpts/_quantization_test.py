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

"""Tests for QAT checkpoint conversion."""

from gemma.gm.ckpts import _quantization
import jax
import jax.numpy as jnp
import numpy as np
import pytest


def test_convert_to_qat_checkpoint_kernel_and_sibling_preserved():
  weight = jnp.ones((3, 3))
  bias = jnp.zeros((3,))
  params = {'attn': {'w': weight, 'bias': bias}}

  converted = _quantization.convert_to_qat_checkpoint(params)

  assert converted['attn']['_SimulateQuantizedEinsum_0']['kernel'] is weight
  assert converted['attn']['bias'] is bias
  assert 'w' not in converted['attn']
  assert 'w' in params['attn']


def test_convert_to_qat_checkpoint_feedforward_both_keys():
  gating = jax.ShapeDtypeStruct((2, 4, 3), jnp.float32)
  linear = jax.ShapeDtypeStruct((4, 3), jnp.float32)

  converted = _quantization.convert_to_qat_checkpoint(
      {'mlp': {'gating_einsum': gating, 'linear': linear}}
  )

  assert (
      converted['mlp']['_SimulateQuantizedEinsum_gating_einsum']['kernel']
      == gating
  )
  assert converted['mlp']['_SimulateQuantizedEinsum_linear']['kernel'] == linear


@pytest.mark.parametrize('key', ['linear', 'gating_einsum'])
def test_convert_to_qat_checkpoint_single_mlp_key(key):
  weight = jnp.ones((2, 3))

  converted = _quantization.convert_to_qat_checkpoint({'proj': {key: weight}})

  expected_key = f'_SimulateQuantizedEinsum_{key}'
  assert list(converted['proj'].keys()) == [expected_key]
  assert converted['proj'][expected_key]['kernel'] is weight


def test_convert_to_qat_checkpoint_non_mapping_leaves():
  np_scale = np.ones((2, 2), dtype=np.float32)
  weight = jnp.ones((2, 2))
  params = {
      'layer': {'w': weight},
      'meta': {
          'optional': None,
          'step': 42,
          'tag': 'linear',
          'np_scale': np_scale,
      },
  }

  converted = _quantization.convert_to_qat_checkpoint(params)

  assert converted['layer']['_SimulateQuantizedEinsum_0']['kernel'] is weight
  assert converted['meta']['optional'] is None
  assert converted['meta']['step'] == 42
  assert converted['meta']['tag'] == 'linear'
  assert converted['meta']['np_scale'] is np_scale


def test_convert_to_qat_checkpoint_nested_submodule_dicts():
  w_gating = jnp.ones((2, 4, 3))
  w_linear = jnp.ones((4, 3))
  params = {
      'mlp': {
          'gating_einsum': {'w': w_gating},
          'linear': {'w': w_linear},
      }
  }

  converted = _quantization.convert_to_qat_checkpoint(params)

  assert (
      converted['mlp']['gating_einsum']['_SimulateQuantizedEinsum_0']['kernel']
      is w_gating
  )
  assert (
      converted['mlp']['linear']['_SimulateQuantizedEinsum_0']['kernel']
      is w_linear
  )


def test_convert_to_qat_checkpoint_mixed_leaf_and_nested_dict():
  w_linear = jnp.ones((4, 3))
  w_sub = jnp.ones((2, 2))
  params = {'linear': w_linear, 'sub': {'w': w_sub}}

  converted = _quantization.convert_to_qat_checkpoint(params)

  assert converted['_SimulateQuantizedEinsum_linear']['kernel'] is w_linear
  assert converted['sub']['_SimulateQuantizedEinsum_0']['kernel'] is w_sub


def test_convert_to_qat_checkpoint_sequence_containers():
  w0 = jnp.ones((2, 2))
  w1 = jnp.ones((3, 2))
  params = {'layers': [{'w': w0}, {'linear': w1}]}

  converted = _quantization.convert_to_qat_checkpoint(params)

  assert converted['layers'][0]['_SimulateQuantizedEinsum_0']['kernel'] is w0
  assert (
      converted['layers'][1]['_SimulateQuantizedEinsum_linear']['kernel'] is w1
  )


def test_convert_to_qat_checkpoint_custom_kernel_key():
  weight = jnp.ones((2, 2))
  converted = _quantization.convert_to_qat_checkpoint(
      {'dense': {'custom_w': weight}}, checkpoint_kernel_key='custom_w'
  )

  assert converted['dense']['_SimulateQuantizedEinsum_0']['kernel'] is weight
