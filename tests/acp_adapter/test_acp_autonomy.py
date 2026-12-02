"""The ACP `_session/steering` extension: inject a prompt into the turn already running.

The extension advertises `_meta.steering.supported`, redirects into a live turn when the runtime
takes mid-turn correction, queues at the session when it does not (or refuses), and asks the client
for a prompt on an unknown session or an empty one. These are the invariant tests for that contract
and for the extension dispatch itself.
"""

import pytest
from acp.exceptions import RequestError

from tests.acp_adapter.test_acp_commands import FakeAgent, make_agent_and_state


def _wire_blocks(text: str) -> list[dict]:
    """An extension payload: the plain dict shape a client puts on the wire."""
    return [{"type": "text", "text": text}]


class _AgentWithoutRedirect(FakeAgent):
    """A runtime that cannot take mid-turn correction: steering must queue instead."""

    def __init__(self):
        super().__init__()
        self._supports_active_turn_redirect = False


def _agent_and_state(fake=None):
    acp_agent, state, _default_fake, _conn = make_agent_and_state()
    if fake is not None:
        state.agent = fake
    return acp_agent, state


@pytest.mark.asyncio
async def test_initialize_advertises_steering_support():
    acp_agent, _state = _agent_and_state()
    response = await acp_agent.initialize(protocol_version=1, client_capabilities={})
    assert response.field_meta["steering"] == {"supported": True}


@pytest.mark.asyncio
async def test_steering_redirects_into_a_running_turn():
    acp_agent, state = _agent_and_state()
    state.is_running = True
    fake = state.agent

    result = await acp_agent.ext_method(
        "session/steering", {"sessionId": state.session_id, "prompt": _wire_blocks("use the simpler fix")})

    assert result == {"outcome": "injected"}
    assert fake.redirects == ["use the simpler fix"]
    assert state.queued_prompts == []


@pytest.mark.asyncio
async def test_steering_queues_for_the_next_turn_when_redirect_is_unsupported():
    acp_agent, state = _agent_and_state(_AgentWithoutRedirect())
    state.is_running = True

    result = await acp_agent.ext_method(
        "session/steering", {"sessionId": state.session_id, "prompt": _wire_blocks("keep going")})

    assert result == {"outcome": "injected"}
    assert state.queued_prompts == ["keep going"]
    assert state.agent.redirects == []


@pytest.mark.asyncio
async def test_steering_queues_when_the_redirect_refuses():
    class Refusing(FakeAgent):
        def redirect(self, text):
            self.redirects.append(text)
            return False

    acp_agent, state = _agent_and_state(Refusing())
    state.is_running = True

    result = await acp_agent.ext_method(
        "session/steering", {"sessionId": state.session_id, "prompt": _wire_blocks("hold on")})

    assert result == {"outcome": "injected"}
    assert state.queued_prompts == ["hold on"]


@pytest.mark.asyncio
async def test_steering_asks_for_a_prompt_when_unknown_or_empty():
    acp_agent, state = _agent_and_state()
    state.is_running = True

    unknown = await acp_agent.ext_method(
        "session/steering", {"sessionId": "nope", "prompt": _wire_blocks("hi")})
    empty = await acp_agent.ext_method("session/steering", {"sessionId": state.session_id, "prompt": []})

    assert unknown == {"outcome": "promptRequired"}
    assert empty == {"outcome": "promptRequired"}
    assert state.queued_prompts == []


@pytest.mark.asyncio
async def test_unknown_extension_method_is_method_not_found():
    acp_agent, _state = _agent_and_state()
    with pytest.raises(RequestError) as excinfo:
        await acp_agent.ext_method("session/nope", {})
    assert excinfo.value.code == RequestError.method_not_found("_session/nope").code
    assert excinfo.value.data == {"method": "_session/nope"}
