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

"""Tests for NPO loss."""

from gemma.gm.losses import _npo
import jax
import jax.numpy as jnp
import numpy as np


def _make_npo_loss(tau: float = 1.0) -> _npo.NpoLoss:
  return _npo.NpoLoss(
      tau=tau,
      tokens='tokens',
      sequence_mask='sequence_mask',
      policy_logits='policy_logits',
      anchor_logits='anchor_logits',
  )


def test_npo_loss_equal_policy_and_anchor_logits():
  batch_size, seq_len, vocab_size = 2, 4, 8
  key = jax.random.PRNGKey(0)
  logits = jax.random.normal(key, (batch_size, seq_len, vocab_size))
  tokens = jax.random.randint(key, (batch_size, seq_len, 1), 0, vocab_size)
  sequence_mask = jnp.ones((batch_size, seq_len, 1), dtype=jnp.bool_)

  values = _make_npo_loss(tau=1.0).get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=logits,
      anchor_logits=logits,
  )

  assert values.shape == (batch_size, 1)
  expected = jnp.full((batch_size, 1), jnp.log(2.0))
  np.testing.assert_allclose(values, expected, rtol=1e-5, atol=1e-5)


def test_npo_loss_unlearning_direction():
  batch_size, seq_len, vocab_size = 1, 2, 4
  tokens = jnp.zeros((batch_size, seq_len, 1), dtype=jnp.int32)
  sequence_mask = jnp.ones((batch_size, seq_len, 1), dtype=jnp.bool_)
  anchor_logits = jnp.zeros((batch_size, seq_len, vocab_size))

  # Lower logit on target token 0 means policy avoids the negative sample.
  lower_policy = jnp.zeros_like(anchor_logits).at[:, :, 0].set(-2.0)
  higher_policy = jnp.zeros_like(anchor_logits).at[:, :, 0].set(2.0)

  loss_fn = _make_npo_loss(tau=1.0)
  lower_loss = loss_fn.get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=lower_policy,
      anchor_logits=anchor_logits,
  )
  higher_loss = loss_fn.get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=higher_policy,
      anchor_logits=anchor_logits,
  )

  assert jnp.all(lower_loss < jnp.log(2.0))
  assert jnp.all(higher_loss > jnp.log(2.0))


def test_npo_loss_tau_scaling():
  batch_size, seq_len, vocab_size = 1, 2, 4
  tokens = jnp.zeros((batch_size, seq_len, 1), dtype=jnp.int32)
  sequence_mask = jnp.ones((batch_size, seq_len, 1), dtype=jnp.bool_)
  anchor_logits = jnp.zeros((batch_size, seq_len, vocab_size))
  policy_logits = jnp.zeros_like(anchor_logits).at[:, :, 0].set(-2.0)

  small_tau_loss = _make_npo_loss(tau=0.1).get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=policy_logits,
      anchor_logits=anchor_logits,
  )
  large_tau_loss = _make_npo_loss(tau=2.0).get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=policy_logits,
      anchor_logits=anchor_logits,
  )

  # Since po_delta < 0, larger tau makes -po_delta larger and lowers the loss.
  assert jnp.all(large_tau_loss < small_tau_loss)


def test_npo_loss_sequence_mask_ignores_padding():
  batch_size, seq_len, vocab_size = 1, 4, 8
  key = jax.random.PRNGKey(1)
  tokens = jax.random.randint(key, (batch_size, seq_len, 1), 0, vocab_size)
  policy_logits = jax.random.normal(key, (batch_size, seq_len, vocab_size))
  anchor_logits = jnp.zeros_like(policy_logits)

  sequence_mask = jnp.array([[[True], [True], [False], [False]]])
  perturbed_policy = policy_logits.at[:, 2:, :].set(100.0)
  perturbed_anchor = anchor_logits.at[:, 2:, :].set(-100.0)

  loss_fn = _make_npo_loss(tau=1.0)
  base_loss = loss_fn.get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=policy_logits,
      anchor_logits=anchor_logits,
  )
  perturbed_loss = loss_fn.get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=perturbed_policy,
      anchor_logits=perturbed_anchor,
  )

  np.testing.assert_allclose(base_loss, perturbed_loss, rtol=1e-5, atol=1e-5)


def test_npo_loss_pairwise_unlearning_and_mask():
  """Unlearning direction holds when trailing tokens are masked & perturbed."""
  batch_size, seq_len, vocab_size = 1, 4, 4
  tokens = jnp.zeros((batch_size, seq_len, 1), dtype=jnp.int32)
  sequence_mask = jnp.array([[[True], [True], [False], [False]]])
  anchor_logits = jnp.zeros((batch_size, seq_len, vocab_size))

  # Valid tokens decrease/increase target logit; padded tokens are reversed
  # with extreme values that must be ignored.
  lower_policy = anchor_logits.at[:, :2, 0].set(-2.0).at[:, 2:, 0].set(100.0)
  higher_policy = anchor_logits.at[:, :2, 0].set(2.0).at[:, 2:, 0].set(-100.0)

  loss_fn = _make_npo_loss(tau=1.0)
  lower_loss = loss_fn.get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=lower_policy,
      anchor_logits=anchor_logits,
  )
  higher_loss = loss_fn.get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=higher_policy,
      anchor_logits=anchor_logits,
  )

  assert jnp.all(lower_loss < jnp.log(2.0))
  assert jnp.all(higher_loss > jnp.log(2.0))


def test_npo_loss_pairwise_tau_and_mask():
  """tau scaling holds when padded tokens are masked out and perturbed."""
  batch_size, seq_len, vocab_size = 1, 4, 4
  tokens = jnp.zeros((batch_size, seq_len, 1), dtype=jnp.int32)
  sequence_mask = jnp.array([[[True], [True], [False], [False]]])
  anchor_logits = jnp.zeros((batch_size, seq_len, vocab_size))
  policy_logits = anchor_logits.at[:, :2, 0].set(-2.0).at[:, 2:, 0].set(100.0)

  small_tau_loss = _make_npo_loss(tau=0.2).get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=policy_logits,
      anchor_logits=anchor_logits,
  )
  large_tau_loss = _make_npo_loss(tau=2.0).get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=policy_logits,
      anchor_logits=anchor_logits,
  )

  assert jnp.all(large_tau_loss < small_tau_loss)


def test_npo_loss_pairwise_unlearning_and_tau():
  """Larger tau amplifies both reward (delta < 0) and penalty (delta > 0)."""
  batch_size, seq_len, vocab_size = 1, 2, 4
  tokens = jnp.zeros((batch_size, seq_len, 1), dtype=jnp.int32)
  sequence_mask = jnp.ones((batch_size, seq_len, 1), dtype=jnp.bool_)
  anchor_logits = jnp.zeros((batch_size, seq_len, vocab_size))

  lower_policy = anchor_logits.at[:, :, 0].set(-2.0)
  higher_policy = anchor_logits.at[:, :, 0].set(2.0)

  small_tau = _make_npo_loss(tau=0.2)
  large_tau = _make_npo_loss(tau=2.0)

  # Lower target prob (desired): larger tau -> smaller loss.
  assert jnp.all(
      large_tau.get_values(
          tokens=tokens,
          sequence_mask=sequence_mask,
          policy_logits=lower_policy,
          anchor_logits=anchor_logits,
      )
      < small_tau.get_values(
          tokens=tokens,
          sequence_mask=sequence_mask,
          policy_logits=lower_policy,
          anchor_logits=anchor_logits,
      )
  )
  # Higher target prob (undesired): larger tau -> larger loss.
  assert jnp.all(
      large_tau.get_values(
          tokens=tokens,
          sequence_mask=sequence_mask,
          policy_logits=higher_policy,
          anchor_logits=anchor_logits,
      )
      > small_tau.get_values(
          tokens=tokens,
          sequence_mask=sequence_mask,
          policy_logits=higher_policy,
          anchor_logits=anchor_logits,
      )
  )
