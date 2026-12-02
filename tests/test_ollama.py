import json

from agent_kemi.ollama import OllamaClient


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        return b'{"message":{"role":"assistant","content":"Done."}}'


def test_ollama_tool_messages_use_native_tool_name_field(monkeypatch):
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(request)
        return FakeResponse()

    monkeypatch.setattr("agent_kemi.ollama.urlopen", fake_urlopen)
    client = OllamaClient("http://127.0.0.1:11434")

    response = client.chat(
        "qwen3:8b",
        [
            {"role": "user", "content": "Search my documents."},
            {
                "role": "tool",
                "tool_name": "search_documents",
                "tool_call_id": "ollama-call",
                "content": "{\"results\":[]}",
            },
        ],
        [{"type": "function", "function": {"name": "search_documents"}}],
    )

    payload = json.loads(requests[0].data)
    assert requests[0].full_url == "http://127.0.0.1:11434/api/chat"
    assert payload["messages"][-1] == {
        "role": "tool",
        "tool_name": "search_documents",
        "content": "{\"results\":[]}",
    }
    assert response["message"]["content"] == "Done."
