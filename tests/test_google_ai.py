import json

from agent_kemi.config import Settings
from agent_kemi.google_ai import GoogleAIClient


class FakeResponse:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        return json.dumps(self.value).encode("utf-8")


def test_google_ai_lists_gemini_generation_models(monkeypatch):
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(request)
        return FakeResponse(
            {
                "models": [
                    {
                        "name": "models/gemini-2.5-flash",
                        "supportedGenerationMethods": ["generateContent"],
                    },
            {
                "name": "models/gemini-2.5-computer-use-preview-10-2025",
                "supportedGenerationMethods": ["generateContent"],
            },
            {
                "name": "models/gemini-2.5-flash-image",
                "supportedGenerationMethods": ["generateContent"],
            },
            {
                "name": "models/gemini-2.5-flash-preview-tts",
                "supportedGenerationMethods": ["generateContent"],
            },
                    {
                        "name": "models/gemini-embedding-001",
                        "supportedGenerationMethods": ["embedContent"],
                    },
                    {
                        "name": "models/embedding-gecko-001",
                        "supportedGenerationMethods": ["embedContent"],
                    },
                    {
                        "name": "models/gemini-exp",
                        "supportedGenerationMethods": ["countTokens"],
                    },
                ]
            }
        )

    monkeypatch.setattr("agent_kemi.google_ai.urlopen", fake_urlopen)
    client = GoogleAIClient("test-secret")

    assert client.list_models() == ["gemini-2.5-flash"]
    assert requests[0].full_url.endswith("/models?pageSize=1000")
    assert requests[0].get_header("X-goog-api-key") == "test-secret"


def test_google_ai_maps_native_function_calls_and_function_responses(monkeypatch):
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(request)
        return FakeResponse(
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "search_documents",
                                        "args": {"query": "garden"},
                                    }
                                }
                            ],
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr("agent_kemi.google_ai.urlopen", fake_urlopen)
    client = GoogleAIClient("test-secret")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_documents",
                "description": "Search local documents.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    messages = [
        {"role": "system", "content": "Use local search when appropriate."},
        {"role": "user", "content": "Search my garden notes."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "search_documents",
                        "arguments": {"query": "garden"},
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_name": "search_documents",
            "tool_call_id": "call_1",
            "content": json.dumps({"results": [{"filename": "garden.md"}]}),
        },
    ]

    result = client.chat("gemini-2.5-flash", messages, tools)
    sent = json.loads(requests[0].data)

    assert requests[0].full_url.endswith("/models/gemini-2.5-flash:generateContent")
    assert requests[0].get_header("X-goog-api-key") == "test-secret"
    assert sent["systemInstruction"]["parts"][0]["text"] == messages[0]["content"]
    assert sent["contents"][0] == {
        "role": "user",
        "parts": [{"text": "Search my garden notes."}],
    }
    assert sent["contents"][1]["role"] == "model"
    assert sent["contents"][1]["parts"][0]["functionCall"]["name"] == "search_documents"
    assert sent["contents"][2]["parts"][0]["functionResponse"] == {
        "name": "search_documents",
        "response": {"results": [{"filename": "garden.md"}]},
    }
    schema = sent["tools"][0]["functionDeclarations"][0]["parameters"]
    assert "additionalProperties" not in schema
    assert result["message"]["tool_calls"][0]["function"]["arguments"] == {"query": "garden"}


def test_settings_reads_gemini_api_key_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_KEMI_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret")

    assert Settings.from_environment().gemini_api_key == "test-secret"
