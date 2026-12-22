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

from gemma.peft import _quantization_utils
import jax.numpy as jnp
import numpy as np
import pytest

_Granularity = _quantization_utils.QuantizationGranularity


def test_reduce_max_all_but_one_axis():
  x = jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4)

  out = _quantization_utils.reduce_max_all_but_one_axis(x, axis=1)
  assert out.shape == (1, 3, 1)
  np.testing.assert_array_equal(out.ravel(), [15, 19, 23])

  # Negative axis, without keepdims.
  out = _quantization_utils.reduce_max_all_but_one_axis(
      x, axis=-1, keepdims=False
  )
  np.testing.assert_array_equal(out, [20, 21, 22, 23])


def test_uniform_quantize_per_channel_default_axis():
  x = jnp.asarray([[1.0, -2.0, 0.5], [0.5, 1.0, -0.25]])
  xq, scale = _quantization_utils.uniform_quantize(
      x, bitwidth=4, granularity=_Granularity.PER_CHANNEL, dtype=jnp.int8
  )
  # Default: one scale per entry of the last axis (max over the other axes).
  assert scale.shape == (1, 3)
  np.testing.assert_allclose(scale, [[7.0, 3.5, 14.0]])
  assert xq.dtype == jnp.int8
  np.testing.assert_array_equal(xq, [[7, -7, 7], [4, 4, -4]])


def test_uniform_quantize_per_channel_axis_to_reduce():
  x = jnp.asarray([[1.0, -2.0, 0.5], [0.5, 1.0, -0.25]])
  _, scale = _quantization_utils.uniform_quantize(
      x,
      bitwidth=4,
      granularity=_Granularity.PER_CHANNEL,
      axis_to_reduce=(1,),
  )
  # One scale per row: 7 / max(|row|).
  np.testing.assert_allclose(scale, [[3.5], [7.0]])


def test_uniform_quantize_per_tensor():
  x = jnp.asarray([[1.0, -4.0], [2.0, 0.5]])
  xq, scale = _quantization_utils.uniform_quantize(
      x, bitwidth=8, granularity=_Granularity.PER_TENSOR, dtype=jnp.int8
  )
  np.testing.assert_allclose(scale, 127 / 4)
  # The largest absolute value maps to the int8 upper bound.
  assert int(jnp.min(xq)) == -127


@pytest.mark.parametrize('bitwidth', [4, 8])
def test_uniform_quantize_round_trip(bitwidth):
  x = jnp.linspace(-3.0, 2.0, 24).reshape(4, 6)
  xq, scale = _quantization_utils.uniform_quantize(
      x,
      bitwidth=bitwidth,
      granularity=_Granularity.PER_CHANNEL,
      dtype=jnp.int8,
  )
  upper_bound = 2 ** (bitwidth - 1) - 1
  assert int(jnp.max(xq)) <= upper_bound
  assert int(jnp.min(xq)) >= -(upper_bound + 1)
  # De-quantization is a division by the scale, with a rounding error of at
  # most half a quantization step.
  error = jnp.abs(xq / scale - x)
  assert bool(jnp.all(error <= 0.5 / scale + 1e-6))


def test_uniform_quantize_unknown_granularity():
  with pytest.raises(ValueError, match='Unknown granularity'):
    _quantization_utils.uniform_quantize(
        jnp.ones((2, 2)), bitwidth=4, granularity=_Granularity.PER_BLOCK
    )


def test_replace_intermediate_keys():
  data = {
      'layer_0': {'_SimulateEinsum_0': {'kernel': 1}},
      'other': 2,
  }
  out = _quantization_utils._replace_intermediate_keys(
      data, '_SimulateEinsum', '_IntEinsum'
  )
  assert out == {
      'layer_0': {'_IntEinsum_0': {'kernel': 1}},
      'other': 2,
  }


@pytest.mark.parametrize(
    'shape, expected',
    [
        ((8, 16), (0,)),  # 2D weight.
        ((4, 16, 8), (1,)),  # Query einsum.
        ((4, 8, 16), (0, 1)),  # Attention output einsum.
        ((2, 3, 16, 4), (2,)),  # 4D weight.
    ],
)
def test_get_axis_to_reduce_from_weight_shape(shape, expected):
  axis = _quantization_utils._get_axis_to_reduce_from_weight_shape(
      shape, head_dim=4, d_model=16
  )
  assert tuple(axis) == expected


def test_get_axis_to_reduce_without_model_dims():
  axis = _quantization_utils._get_axis_to_reduce_from_weight_shape(
      (4, 16, 8), head_dim=-1, d_model=-1
  )
  assert axis is None


def test_get_axis_to_reduce_unsupported_shape():
  with pytest.raises(ValueError, match='Unsupported weight shape'):
    _quantization_utils._get_axis_to_reduce_from_weight_shape(
        (3, 5, 7), head_dim=4, d_model=16
    )


def test_quantize_none_returns_params():
  params = {'w': jnp.ones((2, 2))}
  assert _quantization_utils.quantize(params, method='NONE') is params


def test_quantize_unsupported_method():
  with pytest.raises(ValueError, match='not yet supported'):
    _quantization_utils.quantize({'w': jnp.ones((2, 2))}, method='Q4_0')


def test_quantize_renames_kernels():
  params = {
      'attn': {'w': jnp.ones((4, 8))},
      'mlp': {
          'gating_einsum': jnp.ones((2, 8, 4)),
          'linear': jnp.ones((4, 8)),
      },
      'norm': {'scale': jnp.ones((8,))},
  }
  out = _quantization_utils.quantize(params, method='INT8')

  assert set(out['attn']) == {'_IntEinsum_0'}
  assert set(out['attn']['_IntEinsum_0']) == {'kernel', 'scale'}
  assert out['attn']['_IntEinsum_0']['kernel'].dtype == jnp.int8
  assert set(out['mlp']) == {'_IntEinsum_gating_einsum', '_IntEinsum_linear'}
  # Params without kernels are left untouched.
  np.testing.assert_array_equal(out['norm']['scale'], params['norm']['scale'])


def test_quantize_in_place_keys():
  params = {'attn': {'w': jnp.ones((4, 8))}}
  out = _quantization_utils.quantize(
      params, method='INT4', in_place_keys=True
  )
  assert set(out['attn']) == {'kernel', 'scale'}
  assert out['attn']['kernel'].dtype == jnp.int4
