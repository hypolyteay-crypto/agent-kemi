import pytest

from agent_kemi.agent import AgentError, AgentLoopLimitError, AgentRunner
from agent_kemi.config import Settings
from agent_kemi.google_ai import GoogleAIError
from agent_kemi.store import Store
from agent_kemi.tools import AgentTools


class FakeGoogleAI:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, model, messages, tools):
        self.calls.append({"model": model, "messages": messages, "tools": tools})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def tool_call(name, arguments):
    return {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
        }
    }


def test_agent_returns_to_google_ai_with_document_tool_results(tmp_path):
    store = Store(Settings(data_dir=tmp_path))
    store.add_document("garden.txt", "Rosemary needs plenty of sunlight.")
    google_ai = FakeGoogleAI(
        [
            tool_call("search_documents", {"query": "rosemary sunlight"}),
            {"message": {"role": "assistant", "content": "Rosemary needs plenty of sunlight. [source: garden.txt]"}},
        ]
    )
    runner = AgentRunner(google_ai, AgentTools(store))

    result = runner.run("gemini-2.5-flash", [{"role": "user", "content": "How do I grow rosemary?"}])

    assert result["reply"].endswith("[source: garden.txt]")
    assert result["tool_events"] == [{"tool": "search_documents", "status": "completed"}]
    assert google_ai.calls[1]["messages"][-1]["role"] == "tool"
    assert "plenty of sunlight" in google_ai.calls[1]["messages"][-1]["content"]


def test_mutating_tool_stops_for_confirmation_without_writing(tmp_path):
    store = Store(Settings(data_dir=tmp_path))
    google_ai = FakeGoogleAI([tool_call("create_note", {"filename": "Meeting", "content": "Decisions"})])
    runner = AgentRunner(google_ai, AgentTools(store))

    result = runner.run("local-model", [{"role": "user", "content": "Make a note of the decisions."}])

    assert len(result["pending_actions"]) == 1
    assert result["pending_actions"][0]["kind"] == "create_note"
    assert list(store.settings.notes_dir.iterdir()) == []
    assert len(google_ai.calls) == 1


def test_agent_loop_is_bounded(tmp_path):
    store = Store(Settings(data_dir=tmp_path))
    google_ai = FakeGoogleAI(
        [
            tool_call("search_memory", {"query": "preferences"}),
            tool_call("search_memory", {"query": "preferences"}),
        ]
    )
    runner = AgentRunner(google_ai, AgentTools(store), max_steps=2)

    with pytest.raises(AgentLoopLimitError, match="2-step limit"):
        runner.run("local-model", [{"role": "user", "content": "What do I prefer?"}])


def test_google_ai_errors_are_not_silently_converted_to_chat(tmp_path):
    store = Store(Settings(data_dir=tmp_path))
    google_ai = FakeGoogleAI([GoogleAIError("Google AI unavailable.")])
    runner = AgentRunner(google_ai, AgentTools(store))

    with pytest.raises(GoogleAIError, match="Google AI unavailable"):
        runner.run("gemini-2.5-flash", [{"role": "user", "content": "Hello"}])


def test_model_that_skips_a_required_document_tool_fails_explicitly(tmp_path):
    store = Store(Settings(data_dir=tmp_path))
    google_ai = FakeGoogleAI([{"message": {"role": "assistant", "content": "Here is an unsupported guess."}}])
    runner = AgentRunner(google_ai, AgentTools(store))

    with pytest.raises(AgentError, match="supports function calling"):
        runner.run("text-only-model", [{"role": "user", "content": "Search my documents for the garden plan."}])
