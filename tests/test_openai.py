import json

from agent_kemi.openai import OpenAIClient


class FakeResponse:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        return json.dumps(self.value).encode("utf-8")


def test_openai_client_lists_gpt_models_and_uses_native_tool_calls(monkeypatch):
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(request)
        if request.full_url.endswith("/models"):
            return FakeResponse(
                {"data": [{"id": "gpt-4.1-mini"}, {"id": "text-embedding-3-small"}]}
            )
        return FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_123",
                                    "type": "function",
                                    "function": {
                                        "name": "search_documents",
                                        "arguments": "{\"query\":\"garden\"}",
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr("agent_kemi.openai.urlopen", fake_urlopen)
    client = OpenAIClient("test-secret")

    assert client.list_models() == ["gpt-4.1-mini"]
    result = client.chat(
        "gpt-4.1-mini",
        [
            {"role": "user", "content": "Search my documents."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_123",
                        "type": "function",
                        "function": {"name": "search_documents", "arguments": {"query": "garden"}},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_name": "search_documents",
                "tool_call_id": "call_123",
                "content": "{\"results\":[]}",
            },
        ],
        [{"type": "function", "function": {"name": "search_documents"}}],
    )

    sent = json.loads(requests[1].data)
    assert requests[0].get_header("Authorization") == "Bearer test-secret"
    assert requests[1].full_url.endswith("/chat/completions")
    assert sent["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call_123",
        "content": "{\"results\":[]}",
    }
    assert sent["tools"][0]["function"]["name"] == "search_documents"
    assert result["message"]["tool_calls"][0]["id"] == "call_123"
