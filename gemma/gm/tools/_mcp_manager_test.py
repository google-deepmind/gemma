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

import pytest
from gemma.gm.tools import _mcp_manager


class _FailingEnterClient:

  def __init__(self):
    self.exit_called = False

  async def __aenter__(self):
    raise ConnectionError("connect failed")

  async def __aexit__(self, exc_type, exc_val, exc_tb):
    self.exit_called = True
    raise RuntimeError("exit should not run when enter failed")


def test_mcp_activate_skips_aexit_when_aenter_fails(monkeypatch):
  client = _FailingEnterClient()
  monkeypatch.setattr(_mcp_manager.fastmcp, "Client", _FailingEnterClient)
  handler = _mcp_manager.McpToolHandler(mcp_client=client)
  with pytest.raises(ConnectionError, match="connect failed"):
    with handler:
      pass
  assert not client.exit_called
  assert "_loop" not in handler.__dict__
