# tests/unit/test_state.py
from langchain_core.messages import HumanMessage

from rag_memory.chat.state import AgentState


def test_agent_state_has_required_fields():
    hints = AgentState.__annotations__
    assert "messages" in hints
    assert "user_id" in hints
    assert "session_id" in hints
    assert "retrieved_memories" in hints
    assert "turn_count" in hints


def test_agent_state_can_be_constructed():
    state: AgentState = {
        "messages": [HumanMessage(content="hello")],
        "user_id": "user-abc",
        "session_id": "sess-123",
        "retrieved_memories": [],
        "turn_count": 0,
    }
    assert state["user_id"] == "user-abc"
    assert len(state["messages"]) == 1
