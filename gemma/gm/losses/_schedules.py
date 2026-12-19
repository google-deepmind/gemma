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

"""Helpers for loss attributes that can be a schedule."""

from __future__ import annotations

import dataclasses
from typing import Any, TypeVar

from kauldron import kd

_LossT = TypeVar('_LossT', bound=kd.losses.Loss)


def resolve_schedules(
    loss: _LossT,
    *,
    fields: tuple[str, ...],
    step: Any,
) -> _LossT:
  """Returns `loss` with the scheduled `fields` replaced by their value.

  Like `kd.losses.Loss.weight`, some loss attributes can be either a constant
  or a schedule (a function from step number to value). This evaluates the
  schedules at `step`, so `get_values` only ever sees plain values.

  Args:
    loss: The loss to resolve.
    fields: Names of the attributes which can be a schedule.
    step: The current step number.

  Returns:
    `loss` itself if no field is a schedule, otherwise a copy of `loss` with the
    scheduled fields replaced by their value at `step`.
  """
  scheduled = {
      name: getattr(loss, name)
      for name in fields
      if callable(getattr(loss, name))
  }
  if not scheduled:
    return loss
  if step is None:
    raise ValueError(
        f'{type(loss).__name__}: {", ".join(sorted(scheduled))} is a'
        ' schedule, so step is required.'
    )
  return dataclasses.replace(
      loss, **{name: schedule(step) for name, schedule in scheduled.items()}
  )
