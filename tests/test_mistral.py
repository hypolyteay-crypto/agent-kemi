import json

from agent_kemi.config import Settings
from agent_kemi.mistral import MistralClient


class FakeResponse:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        return json.dumps(self.value).encode("utf-8")


def test_mistral_client_lists_chat_models_and_uses_native_tool_calls(monkeypatch):
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(request)
        if request.full_url.endswith("/models"):
            return FakeResponse(
                {
                    "data": [
                        {
                            "id": "mistral-large-latest",
                            "capabilities": {"completion_chat": True, "function_calling": True},
                        },
                        {
                            "id": "ministral-3b-latest",
                            "capabilities": {"completion_chat": True, "function_calling": False},
                        },
                        {
                            "id": "voxtral-small-transcribe-3-0",
                            "capabilities": {"audio_transcription": True},
                        },
                        {
                            "id": "mistral-embed",
                            "capabilities": {"embedding": True},
                        },
                        {"id": "legacy-model-id"},
                    ]
                }
            )
        return FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Found it.",
                            "tool_calls": [],
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr("agent_kemi.mistral.urlopen", fake_urlopen)
    client = MistralClient("test-secret")

    assert client.list_models() == ["mistral-large-latest"]
    result = client.chat(
        "mistral-large-latest",
        [{"role": "user", "content": "Hello"}],
        [{"type": "function", "function": {"name": "search_documents"}}],
    )

    assert requests[0].full_url == "https://api.mistral.ai/v1/models"
    assert requests[1].full_url == "https://api.mistral.ai/v1/chat/completions"
    assert requests[0].get_header("Authorization") == "Bearer test-secret"
    assert json.loads(requests[1].data)["tools"][0]["function"]["name"] == "search_documents"
    assert result["message"]["content"] == "Found it."


def test_settings_reads_mistral_api_key_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_KEMI_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MISTRAL_API_KEY", "test-secret")

    assert Settings.from_environment().mistral_api_key == "test-secret"
