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

"""Tests that each LoRA config gets its own `nn.jit` trace."""

from absl.testing import absltest
from flax import linen as nn
from gemma.diffusion.hackable_diffusion_adapter.hd import lora
import jax
import jax.numpy as jnp


class _JitModel(nn.Module):
  """Model with `nn.jit`, like the Gemma models."""

  @nn.jit
  @nn.compact
  def __call__(self, x):
    return nn.Dense(8, name='dense_b')(nn.Dense(8, name='dense_a')(x))


def _lora_ranks(**kwargs):
  """Returns the rank of each layer that has LoRA params."""
  model = lora.LoRA(model=_JitModel(), **kwargs)
  params = model.init(jax.random.key(0), jnp.zeros((1, 4)))['params']
  return {
      name: layer['lora']['a'].shape[-1]
      for name, layer in params.items()
      if 'lora' in layer
  }


class LoRAJitCacheTest(absltest.TestCase):

  def test_configs_in_one_process(self):
    jax.clear_caches()  # Start without the traces of the other tests.
    for _ in range(2):
      self.assertEqual(_lora_ranks(rank=2), {'dense_a': 2, 'dense_b': 2})
      self.assertEqual(_lora_ranks(rank=3), {'dense_a': 3, 'dense_b': 3})
      self.assertEqual(
          _lora_ranks(rank=3, target_modules=['dense_a']), {'dense_a': 3}
      )
      self.assertEqual(
          _lora_ranks(rank=3, target_modules=['dense_b']), {'dense_b': 3}
      )


if __name__ == '__main__':
  absltest.main()
