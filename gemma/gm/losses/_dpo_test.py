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

"""Tests for DPO loss."""

from gemma.gm.losses import _dpo
import jax
import jax.numpy as jnp
import numpy as np


def test_dpo_loss_equal_policy_and_anchor_logits():
  batch_size, num_choices, seq_len, vocab_size = 2, 2, 4, 8
  key = jax.random.PRNGKey(0)
  logits = jax.random.normal(
      key, (batch_size, num_choices, seq_len, vocab_size)
  )
  tokens = jax.random.randint(
      key, (batch_size, num_choices, seq_len), 0, vocab_size
  )
  sequence_mask = jnp.ones((batch_size, num_choices, seq_len), dtype=jnp.bool_)

  loss_fn = _dpo.DpoLoss(
      tau=0.1,
      label_smoothing=0.0,
      tokens='tokens',
      sequence_mask='sequence_mask',
      policy_logits='policy_logits',
      anchor_logits='anchor_logits',
  )
  values = loss_fn.get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=logits,
      anchor_logits=logits,
  )

  assert values.shape == (batch_size, 1)
  expected = jnp.full((batch_size, 1), jnp.log(2.0))
  np.testing.assert_allclose(values, expected, rtol=1e-5, atol=1e-5)


def test_dpo_loss_prefers_chosen_over_rejected():
  batch_size, num_choices, seq_len, vocab_size = 1, 2, 2, 4
  tokens = jnp.zeros((batch_size, num_choices, seq_len), dtype=jnp.int32)
  sequence_mask = jnp.ones((batch_size, num_choices, seq_len), dtype=jnp.bool_)
  anchor_logits = jnp.zeros((batch_size, num_choices, seq_len, vocab_size))

  # Choice 0 (chosen) gets high logit on target token 0; choice 1 gets low.
  policy_logits = jnp.zeros((batch_size, num_choices, seq_len, vocab_size))
  policy_logits = policy_logits.at[:, 0, :, 0].set(2.0)
  policy_logits = policy_logits.at[:, 1, :, 0].set(-2.0)

  loss_fn = _dpo.DpoLoss(
      tau=0.5,
      label_smoothing=0.0,
      tokens='tokens',
      sequence_mask='sequence_mask',
      policy_logits='policy_logits',
      anchor_logits='anchor_logits',
  )
  chosen_loss = loss_fn.get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=policy_logits,
      anchor_logits=anchor_logits,
  )
  # Flipping chosen and rejected should give loss > ln(2).
  flipped_loss = loss_fn.get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=policy_logits[:, ::-1, :, :],
      anchor_logits=anchor_logits,
  )

  assert jnp.all(chosen_loss < jnp.log(2.0))
  assert jnp.all(flipped_loss > jnp.log(2.0))


def test_dpo_loss_tau_scaling():
  batch_size, num_choices, seq_len, vocab_size = 1, 2, 2, 4
  tokens = jnp.zeros((batch_size, num_choices, seq_len), dtype=jnp.int32)
  sequence_mask = jnp.ones((batch_size, num_choices, seq_len), dtype=jnp.bool_)
  anchor_logits = jnp.zeros((batch_size, num_choices, seq_len, vocab_size))

  policy_logits = jnp.zeros((batch_size, num_choices, seq_len, vocab_size))
  policy_logits = policy_logits.at[:, 0, :, 0].set(2.0)
  policy_logits = policy_logits.at[:, 1, :, 0].set(-2.0)

  small_tau_loss = _dpo.DpoLoss(
      tau=0.1,
      label_smoothing=0.0,
      tokens='tokens',
      sequence_mask='sequence_mask',
      policy_logits='policy_logits',
      anchor_logits='anchor_logits',
  ).get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=policy_logits,
      anchor_logits=anchor_logits,
  )
  large_tau_loss = _dpo.DpoLoss(
      tau=1.0,
      label_smoothing=0.0,
      tokens='tokens',
      sequence_mask='sequence_mask',
      policy_logits='policy_logits',
      anchor_logits='anchor_logits',
  ).get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=policy_logits,
      anchor_logits=anchor_logits,
  )

  # Since po_delta > 0, larger tau increases po_delta and lowers the loss.
  assert jnp.all(large_tau_loss < small_tau_loss)


def test_dpo_loss_label_smoothing_symmetry():
  batch_size, num_choices, seq_len, vocab_size = 1, 2, 2, 4
  tokens = jnp.zeros((batch_size, num_choices, seq_len), dtype=jnp.int32)
  sequence_mask = jnp.ones((batch_size, num_choices, seq_len), dtype=jnp.bool_)
  anchor_logits = jnp.zeros((batch_size, num_choices, seq_len, vocab_size))

  policy_logits = jnp.zeros((batch_size, num_choices, seq_len, vocab_size))
  policy_logits = policy_logits.at[:, 0, :, 0].set(2.0)
  policy_logits = policy_logits.at[:, 1, :, 0].set(-2.0)

  loss_fn = _dpo.DpoLoss(
      tau=0.5,
      label_smoothing=0.5,
      tokens='tokens',
      sequence_mask='sequence_mask',
      policy_logits='policy_logits',
      anchor_logits='anchor_logits',
  )
  loss_a = loss_fn.get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=policy_logits,
      anchor_logits=anchor_logits,
  )
  loss_b = loss_fn.get_values(
      tokens=tokens,
      sequence_mask=sequence_mask,
      policy_logits=policy_logits[:, ::-1, :, :],
      anchor_logits=anchor_logits,
  )

  np.testing.assert_allclose(loss_a, loss_b, rtol=1e-5, atol=1e-5)


def test_dpo_loss_sequence_mask_ignores_padding():
  batch_size, num_choices, seq_len, vocab_size = 1, 2, 4, 8
  key = jax.random.PRNGKey(1)
  tokens = jax.random.randint(
      key, (batch_size, num_choices, seq_len), 0, vocab_size
  )
  policy_logits = jax.random.normal(
      key, (batch_size, num_choices, seq_len, vocab_size)
  )
  anchor_logits = jnp.zeros_like(policy_logits)

  # Mask out the last two tokens.
  sequence_mask = jnp.array(
      [[[True, True, False, False], [True, True, False, False]]]
  )

  # Perturb logits on masked-out positions with large values.
  perturbed_policy = policy_logits.at[:, :, 2:, :].set(100.0)
  perturbed_anchor = anchor_logits.at[:, :, 2:, :].set(-100.0)

  loss_fn = _dpo.DpoLoss(
      tau=0.1,
      label_smoothing=0.0,
      tokens='tokens',
      sequence_mask='sequence_mask',
      policy_logits='policy_logits',
      anchor_logits='anchor_logits',
  )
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
