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

"""Tests for schedules in `DpoLoss` and `NpoLoss`."""

from gemma import gm
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

_B, _L, _V = 2, 3, 5

_SCHEDULE = optax.linear_schedule(0.1, 0.5, transition_steps=100)


def _dpo_inputs():
  k0, k1, k2 = jax.random.split(jax.random.PRNGKey(0), 3)
  return dict(
      tokens=jax.random.randint(k0, (_B, 2, _L), 0, _V),
      sequence_mask=jnp.ones((_B, 2, _L), jnp.bool_),
      policy_logits=jax.random.normal(k1, (_B, 2, _L, _V)),
      anchor_logits=jax.random.normal(k2, (_B, 2, _L, _V)),
  )


def _npo_inputs():
  k0, k1, k2 = jax.random.split(jax.random.PRNGKey(0), 3)
  return dict(
      tokens=jax.random.randint(k0, (_B, _L, 1), 0, _V),
      sequence_mask=jnp.ones((_B, _L, 1), jnp.bool_),
      policy_logits=jax.random.normal(k1, (_B, _L, _V)),
      anchor_logits=jax.random.normal(k2, (_B, _L, _V)),
  )


@pytest.mark.parametrize('step', [0, 50, 200])
def test_dpo_tau_schedule(step):
  inputs = _dpo_inputs()
  scheduled = gm.losses.DpoLoss(tau=_SCHEDULE)(step=step, **inputs)
  constant = gm.losses.DpoLoss(tau=float(_SCHEDULE(step)))(**inputs)
  np.testing.assert_allclose(scheduled, constant, rtol=1e-6)


@pytest.mark.parametrize('step', [0, 50, 200])
def test_dpo_label_smoothing_schedule(step):
  inputs = _dpo_inputs()
  scheduled = gm.losses.DpoLoss(label_smoothing=_SCHEDULE)(
      step=step, **inputs
  )
  constant = gm.losses.DpoLoss(label_smoothing=float(_SCHEDULE(step)))(
      **inputs
  )
  np.testing.assert_allclose(scheduled, constant, rtol=1e-6)


@pytest.mark.parametrize('step', [0, 50, 200])
def test_npo_tau_schedule(step):
  inputs = _npo_inputs()
  scheduled = gm.losses.NpoLoss(tau=_SCHEDULE)(step=step, **inputs)
  constant = gm.losses.NpoLoss(tau=float(_SCHEDULE(step)))(**inputs)
  np.testing.assert_allclose(scheduled, constant, rtol=1e-6)


def test_schedule_from_context():
  # This is the path used by the trainer (`get_state_from_context`).
  inputs = _dpo_inputs()
  context = {
      'step': 50,
      'batch': {
          'targets': inputs['tokens'],
          'mask': inputs['sequence_mask'],
      },
      'preds': {
          'policy': inputs['policy_logits'],
          'anchor': inputs['anchor_logits'],
      },
  }
  keys = dict(
      tokens='batch.targets',
      sequence_mask='batch.mask',
      policy_logits='preds.policy',
      anchor_logits='preds.anchor',
  )
  scheduled = gm.losses.DpoLoss(tau=_SCHEDULE, **keys)(context=context)
  constant = gm.losses.DpoLoss(tau=float(_SCHEDULE(50)), **keys)(**inputs)
  np.testing.assert_allclose(scheduled, constant, rtol=1e-6)


def test_schedule_under_jit():
  inputs = _dpo_inputs()
  loss = gm.losses.DpoLoss(tau=_SCHEDULE)

  @jax.jit
  def compute(step):
    return loss(step=step, **inputs)

  constant = gm.losses.DpoLoss(tau=float(_SCHEDULE(50)))(**inputs)
  np.testing.assert_allclose(compute(jnp.asarray(50)), constant, rtol=1e-6)


def test_schedule_without_step_raises():
  with pytest.raises(ValueError, match='tau is a schedule'):
    gm.losses.DpoLoss(tau=_SCHEDULE)(**_dpo_inputs())


def test_constant_does_not_need_step():
  # Unchanged behavior when no schedule is used.
  loss = gm.losses.NpoLoss(tau=0.5)(**_npo_inputs())
  assert np.isfinite(loss)
