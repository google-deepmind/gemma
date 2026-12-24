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

"""Tests for quantization utilities (variability-aware family checking)."""

from gemma.peft import _quantization_utils as qutils
import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.parametrize('axis', [0, 1, -1, -2])
@pytest.mark.parametrize('keepdims', [True, False])
def test_reduce_max_all_but_one_axis(axis, keepdims):
  x = jnp.array(
      [
          [[1.0, 5.0], [3.0, 2.0]],
          [[4.0, 0.0], [2.0, 6.0]],
      ]
  )
  result = qutils.reduce_max_all_but_one_axis(x, axis=axis, keepdims=keepdims)

  norm_axis = axis + x.ndim if axis < 0 else axis
  reduce_dims = tuple(i for i in range(x.ndim) if i != norm_axis)
  expected = jnp.max(x, axis=reduce_dims, keepdims=keepdims)

  assert result.shape == expected.shape
  np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    'bitwidth, dtype',
    [
        (4, jnp.int4),
        (8, jnp.int8),
    ],
)
@pytest.mark.parametrize(
    'granularity, axis_to_reduce',
    [
        (qutils.QuantizationGranularity.PER_TENSOR, None),
        (qutils.QuantizationGranularity.PER_CHANNEL, None),
        (qutils.QuantizationGranularity.PER_CHANNEL, 0),
        (qutils.QuantizationGranularity.PER_CHANNEL, 1),
    ],
)
def test_uniform_quantize_valid_family(
    bitwidth, dtype, granularity, axis_to_reduce
):
  key = jax.random.PRNGKey(0)
  x = jax.random.normal(key, (4, 8))

  x_q, scale = qutils.uniform_quantize(
      x,
      bitwidth=bitwidth,
      granularity=granularity,
      dtype=dtype,
      axis_to_reduce=axis_to_reduce,
  )

  upper_bound = 2 ** (bitwidth - 1) - 1
  lower_bound = -(2 ** (bitwidth - 1))
  assert x_q.shape == x.shape
  assert x_q.dtype == dtype
  assert jnp.all(x_q >= lower_bound)
  assert jnp.all(x_q <= upper_bound)
  assert jnp.all(scale >= qutils._NON_ZERO_DIVISION_EPS)

  # Dequantize round-trip should approximate original values.
  dequantized = x_q.astype(jnp.float32) / scale
  max_abs = jnp.max(jnp.abs(x))
  atol = float(max_abs / upper_bound) + 1e-5
  np.testing.assert_allclose(dequantized, x, atol=atol, rtol=1e-4)


def test_uniform_quantize_bounds_clipping():
  x = jnp.array([-10.0, 0.0, 10.0], dtype=jnp.float32)
  x_q, scale = qutils.uniform_quantize(
      x,
      bitwidth=4,
      granularity=qutils.QuantizationGranularity.PER_TENSOR, # type: ignore
      dtype=jnp.int4, # type: ignore
  )
  np.testing.assert_array_equal(x_q, jnp.array([-7, 0, 7], dtype=jnp.int4))
  assert jnp.all(scale > 0)


def test_uniform_quantize_unsupported_granularity_raises():
  x = jnp.ones((2, 2))
  with pytest.raises(ValueError, match='Unknown granularity'):
    qutils.uniform_quantize(
        x,
        bitwidth=4,
        granularity=qutils.QuantizationGranularity.PER_BLOCK, # type: ignore
    )


@pytest.mark.parametrize(
    'shape, head_dim, d_model, expected',
    [
        ((2, 4), -1, 4, None),
        ((2, 4), 2, -1, None),
        ((2, 4), 2, 4, (0,)),
        ((2, 4, 8), 2, 4, (1,)),  # q_einsum
        ((2, 8, 4), 2, 4, (0, 1)),  # attn_out
        ((3, 8, 4), 2, 4, (2,)),  # gate_einsum
        ((2, 3, 4, 5), 2, 4, (2,)),  # 4D
    ],
)
def test_get_axis_to_reduce_from_weight_shape_valid(
    shape, head_dim, d_model, expected
):
  result = qutils._get_axis_to_reduce_from_weight_shape(
      shape, head_dim=head_dim, d_model=d_model
  )
  assert result == expected


@pytest.mark.parametrize(
    'shape',
    [
        (4,),
        (3, 5, 7),
        (1, 2, 3, 4, 5),
    ],
)
def test_get_axis_to_reduce_from_weight_shape_invalid_raises(shape):
  with pytest.raises(ValueError, match='Unsupported weight shape'):
    qutils._get_axis_to_reduce_from_weight_shape(shape, head_dim=2, d_model=4)


@pytest.mark.parametrize(
    'method',
    [qutils.QuantizationMethod.NONE, 'none'],
)
def test_quantize_none_returns_unchanged(method):
  params = {'layer_0': {'w': jnp.ones((2, 4))}}
  result = qutils.quantize(params, method=method)
  assert result is params


@pytest.mark.parametrize(
    'method',
    [
        qutils.QuantizationMethod.Q4_0,
        qutils.QuantizationMethod.Q4_0_TRANSPOSE,
        qutils.QuantizationMethod.SFP8,
    ],
)
def test_quantize_unsupported_method_raises(method):
  params = {'layer_0': {'w': jnp.ones((2, 4))}}
  with pytest.raises(ValueError, match='not yet supported'):
    qutils.quantize(params, method=method)


@pytest.mark.parametrize(
    'method, expected_dtype',
    [
        (qutils.QuantizationMethod.INT4, jnp.int4),
        (qutils.QuantizationMethod.INT8, jnp.int8),
        ('int4', jnp.int4),
        ('int8', jnp.int8),
    ],
)
@pytest.mark.parametrize('in_place_keys', [False, True])
def test_quantize_checkpoint_kernel_family(
    method, expected_dtype, in_place_keys
):
  head_dim, d_model = 2, 4
  params = {
      'layer_0': {
          'attn': {
              'q_einsum': {
                  'w': jnp.arange(1, 1 + head_dim * d_model * 3, dtype=jnp.float32).reshape(
                      head_dim, d_model, 3
                  )
              }
          }
      },
      'plain_array': jnp.array([1.0, 2.0]),
  }
  q_params = qutils.quantize(
      params, method=method, in_place_keys=in_place_keys
  )

  # Plain jax.Array leaves must remain untouched.
  np.testing.assert_array_equal(q_params['plain_array'], params['plain_array'])

  q_node = q_params['layer_0']['attn']['q_einsum']
  assert 'w' not in q_node
  if in_place_keys:
    assert q_node['kernel'].dtype == expected_dtype
    assert 'scale' in q_node
  else:
    assert q_node['_IntEinsum_0']['kernel'].dtype == expected_dtype
    assert 'scale' in q_node['_IntEinsum_0']


@pytest.mark.parametrize('in_place_keys', [False, True])
def test_quantize_no_layer0_dims_and_custom_key(in_place_keys):
  params = {'dense': {'custom_w': jnp.arange(1.0, 9.0).reshape(2, 4)}}
  q_params = qutils.quantize(
      params,
      method=qutils.QuantizationMethod.INT4,
      checkpoint_kernel_key='custom_w',
      in_place_keys=in_place_keys,
  )
  node = q_params['dense']
  assert 'custom_w' not in node
  if in_place_keys:
    assert node['kernel'].dtype == jnp.int4
    assert 'scale' in node
  else:
    assert node['_IntEinsum_0']['kernel'].dtype == jnp.int4
    assert 'scale' in node['_IntEinsum_0'] # type: ignore


@pytest.mark.parametrize('in_place_keys', [False, True])
def test_quantize_feedforward_keys(in_place_keys):
  params = {
      'mlp': {
          'gating_einsum': jnp.arange(1.0, 9.0).reshape(2, 4),
          'linear': jnp.arange(1.0, 9.0).reshape(4, 2),
      }
  }
  q_params = qutils.quantize(
      params,
      method=qutils.QuantizationMethod.INT8,
      in_place_keys=in_place_keys,
  )
  mlp = q_params['mlp']
  assert 'gating_einsum' not in mlp
  assert 'linear' not in mlp
  if in_place_keys:
    assert mlp['kernel'].dtype == jnp.int8
    assert 'scale' in mlp
  else:
    assert mlp['_IntEinsum_gating_einsum']['kernel'].dtype == jnp.int8
    assert mlp['_IntEinsum_linear']['kernel'].dtype == jnp.int8


def test_replace_intermediate_keys():
  data = {
      'old_layer_0': {
          'old_sub': jnp.array([1, 2, 3]),
          'keep': 42,
      },
      'unchanged': 'text',
  }
  result = qutils._replace_intermediate_keys(data, 'old_', 'new_')
  assert 'new_layer_0' in result
  assert 'old_layer_0' not in result
  assert 'new_sub' in result['new_layer_0']
  assert result['new_layer_0']['keep'] == 42
  assert result['unchanged'] == 'text'
  np.testing.assert_array_equal(
      result['new_layer_0']['new_sub'], jnp.array([1, 2, 3])
  )
