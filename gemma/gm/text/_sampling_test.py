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

from gemma import gm
from gemma.gm.text import _sampling
import jax.numpy
import numpy as np


def test_greedy_sampling():
  sampling = gm.text.Greedy()
  rng = jax.random.PRNGKey(0)
  batch_size = 2
  vocab_size = 3
  logits = jax.random.normal(rng, shape=(batch_size, vocab_size))
  tokens = sampling.get_next_tokens(logits, rng)
  assert tokens.shape == (batch_size,)


def test_random_sampling():
  sampling = gm.text.RandomSampling()
  rng = jax.random.PRNGKey(0)
  batch_size = 2
  vocab_size = 3
  logits = jax.random.normal(rng, shape=(batch_size, vocab_size))
  tokens = sampling.get_next_tokens(logits, rng)
  assert tokens.shape == (batch_size,)


def test_topk_sampling():
  sampling = gm.text.TopkSampling(k=3)
  rng = jax.random.PRNGKey(0)
  batch_size = 2
  vocab_size = 5
  logits = jax.random.normal(rng, shape=(batch_size, vocab_size))
  tokens = sampling.get_next_tokens(logits, rng)
  assert tokens.shape == (batch_size,)


def test_topp_sampling():
  sampling = gm.text.TopPSampling(p=0.9)
  rng = jax.random.PRNGKey(0)
  batch_size = 2
  vocab_size = 5
  logits = jax.random.normal(rng, shape=(batch_size, vocab_size))
  tokens = sampling.get_next_tokens(logits, rng)
  assert tokens.shape == (batch_size,)


def test_topp_sampling_with_skewed_logits():
  sampling = gm.text.TopPSampling(p=0.6)
  rng = jax.random.PRNGKey(2)
  # Probabilities after softmax: [0.64, 0.23, 0.09, 0.03, 0.01].
  logits = jax.numpy.array([
      [5.0, 4.0, 3.0, 2.0, 1.0],
  ])
  tokens = sampling.get_next_tokens(logits, rng)
  np.testing.assert_array_equal(tokens, [0])


def test_top1_sampling_matches_greedy_sampling():
  greedy = gm.text.Greedy()
  top1_sampling = gm.text.TopkSampling(k=1)
  rng = jax.random.PRNGKey(0)
  batch_size = 2
  vocab_size = 5
  logits = jax.random.normal(rng, shape=(batch_size, vocab_size))
  tokens_greedy = greedy.get_next_tokens(logits, rng)
  tokens_top1 = top1_sampling.get_next_tokens(logits, rng)
  np.testing.assert_array_equal(tokens_greedy, tokens_top1)


def test_bfloat16_sampling_matches_float32():
  keys = jax.random.split(jax.random.PRNGKey(0), 256)
  logits_bf16 = jax.numpy.zeros((1, 2048), dtype=jax.numpy.bfloat16)
  logits_f32 = logits_bf16.astype(jax.numpy.float32)

  for sampling in [
      gm.text.RandomSampling(temperature=1.0),
      gm.text.TopkSampling(k=2048, temperature=1.0),
      gm.text.TopPSampling(p=0.95, temperature=1.0),
      gm.text.TopPSampling(p=1.0, temperature=1.0),
  ]:
    sample_fn = jax.jit(
        jax.vmap(
            lambda k, x, s=sampling: s.get_next_tokens(x, k)[0],
            in_axes=(0, None),
        )
    )
    draws_bf16 = sample_fn(keys, logits_bf16)
    draws_f32 = sample_fn(keys, logits_f32)
    np.testing.assert_array_equal(draws_bf16, draws_f32)
    assert 0.35 < float(jax.numpy.mean(draws_bf16 < 1024)) < 0.65


def test_float16_sampling_low_temperature_does_not_overflow():
  logits_f16 = jax.numpy.array([[500.0, 501.0]], dtype=jax.numpy.float16)
  rng = jax.random.PRNGKey(0)
  for sampling in [
      gm.text.RandomSampling(temperature=0.005),
      gm.text.TopkSampling(k=2, temperature=0.005),
      gm.text.TopPSampling(p=0.9, temperature=0.005),
  ]:
    tokens = sampling.get_next_tokens(logits_f16, rng)
    np.testing.assert_array_equal(tokens, [1])


def test_topp_sampling_edge_cases():
  rng = jax.random.PRNGKey(1)
  logits = jax.numpy.array(
      [[1.0, 5.0, 2.0, -jax.numpy.inf]], dtype=jax.numpy.bfloat16
  )

  # p=0.0 selects the argmax token.
  tok_p0 = gm.text.TopPSampling(p=0.0).get_next_tokens(logits, rng)
  np.testing.assert_array_equal(tok_p0, [1])

  # Non-power-of-2 vocab with p close to 1.0 stays in-bounds and matches f32.
  logits_1000 = jax.numpy.concatenate(
      [
          jax.numpy.zeros((1, 999), dtype=jax.numpy.bfloat16),
          jax.numpy.full((1, 1), -10.0, dtype=jax.numpy.bfloat16),
      ],
      axis=-1,
  )
  topp_999 = gm.text.TopPSampling(p=0.999)
  np.testing.assert_array_equal(
      topp_999.get_next_tokens(logits_1000, rng),
      topp_999.get_next_tokens(logits_1000.astype(jax.numpy.float32), rng),
  )


def test_upcast_logits_preserves_float64():
  with jax.enable_x64():
    logits_f64 = jax.numpy.array([[1.0, 2.0, 3.0]], dtype=jax.numpy.float64)
    # pylint: disable=protected-access
    assert _sampling._upcast_logits(logits_f64).dtype == jax.numpy.float64
    # pylint: enable=protected-access
    rng = jax.random.PRNGKey(0)
    for sampling in [
        gm.text.RandomSampling(),
        gm.text.TopkSampling(k=2),
        gm.text.TopPSampling(p=0.9),
    ]:
      tokens = sampling.get_next_tokens(logits_f64, rng)
      assert tokens.shape == (1,)
