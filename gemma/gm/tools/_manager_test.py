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

import dataclasses

import dialog
from gemma.gm.tools import _manager


@dataclasses.dataclass(frozen=True, kw_only=True)
class _DummyToolHandler(_manager.ToolHandlerBase):

  def _tools(self):
    return ["dummy_tool"]

  def _call_tool(self, name, arguments):
    return None


def test_add_system_prompt_empty_conversation():
  handler = _DummyToolHandler()
  conv = handler.add_system_prompt(dialog.Conversation())
  assert len(conv) == 1
  assert isinstance(conv[0], dialog.System)
