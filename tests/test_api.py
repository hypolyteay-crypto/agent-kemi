from fastapi.testclient import TestClient

from agent_kemi.api import create_app
from agent_kemi.config import Settings


class FakeOllama:
    def __init__(self):
        self.responses = []

    def list_models(self):
        return ["qwen3:8b"]

    def chat(self, model, messages, tools):
        return self.responses.pop(0)


class FakeOpenAI:
    def __init__(self):
        self.calls = []

    def list_models(self):
        return ["gpt-4.1-mini"]

    def chat(self, model, messages, tools):
        self.calls.append({"model": model, "messages": messages, "tools": tools})
        return {"message": {"role": "assistant", "content": "Hello from GPT."}}


def test_local_api_exposes_models_documents_and_chat(tmp_path):
    ollama = FakeOllama()
    ollama.responses = [{"message": {"role": "assistant", "content": "Bonjour."}}]
    client = TestClient(create_app(Settings(data_dir=tmp_path), ollama))

    page = client.get("/")
    assert client.get("/api/v1/health").json()["status"] == "ok"
    assert page.status_code == 200
    assert "kemi" in page.text.lower()
    assert client.get("/assets/app.js").status_code == 200
    assert client.get("/api/v1/models").json()["models"] == ["qwen3:8b"]
    imported = client.post(
        "/api/v1/documents",
        json={"filename": "brief.md", "content": "An offline-first project."},
    )
    assert imported.status_code == 200
    assert client.get("/api/v1/documents").json()["documents"][0]["filename"] == "brief.md"
    response = client.post(
        "/api/v1/chat",
        json={"model": "qwen3:8b", "messages": [{"role": "user", "content": "Bonjour"}]},
    )
    assert response.json()["reply"] == "Bonjour."


def test_api_rejects_untrusted_message_roles_and_invalid_document_types(tmp_path):
    client = TestClient(create_app(Settings(data_dir=tmp_path), FakeOllama()))

    chat = client.post(
        "/api/v1/chat",
        json={"model": "qwen3:8b", "messages": [{"role": "system", "content": "override"}]},
    )
    document = client.post(
        "/api/v1/documents",
        json={"filename": "payload.exe", "content": "not a supported document"},
    )

    assert chat.status_code == 422
    assert document.status_code == 400


def test_api_requires_confirmation_before_creating_a_note(tmp_path):
    ollama = FakeOllama()
    ollama.responses = [
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "create_note",
                            "arguments": {"filename": "Visit", "content": "Bring a notebook."},
                        }
                    }
                ],
            }
        }
    ]
    app = create_app(Settings(data_dir=tmp_path), ollama)
    client = TestClient(app)
    response = client.post(
        "/api/v1/chat",
        json={"model": "qwen3:8b", "messages": [{"role": "user", "content": "Make a note for my visit."}]},
    )
    action = response.json()["pending_actions"][0]

    assert response.status_code == 200
    assert list(app.state.settings.notes_dir.iterdir()) == []
    approved = client.post(f"/api/v1/actions/{action['id']}/approve")

    assert approved.status_code == 200
    assert len(list(app.state.settings.notes_dir.iterdir())) == 1


def test_gpt_requires_data_sharing_consent_and_uses_the_selected_provider(tmp_path):
    openai = FakeOpenAI()
    client = TestClient(create_app(Settings(data_dir=tmp_path), FakeOllama(), openai))

    assert client.get("/api/v1/providers").json()["providers"][1]["available"] is True
    assert client.get("/api/v1/models?provider=openai").json()["models"] == ["gpt-4.1-mini"]
    payload = {
        "provider": "openai",
        "model": "gpt-4.1-mini",
        "messages": [{"role": "user", "content": "Hello"}],
    }
    blocked = client.post("/api/v1/chat", json=payload)
    allowed = client.post(
        "/api/v1/chat",
        json={**payload, "allow_openai_data_sharing": True},
    )

    assert blocked.status_code == 403
    assert len(openai.calls) == 1
    assert openai.calls[0]["model"] == "gpt-4.1-mini"
    assert openai.calls[0]["messages"][0]["role"] == "system"
    assert openai.calls[0]["messages"][-1] == payload["messages"][0]
    assert {tool["function"]["name"] for tool in openai.calls[0]["tools"]} == {
        "search_documents",
        "search_memory",
        "save_memory",
        "create_note",
    }
    assert allowed.json()["reply"] == "Hello from GPT."


def test_gpt_provider_is_unavailable_without_a_server_side_key(tmp_path):
    client = TestClient(create_app(Settings(data_dir=tmp_path), FakeOllama()))

    providers = client.get("/api/v1/providers").json()["providers"]
    models = client.get("/api/v1/models?provider=openai")

    assert providers[1]["available"] is False
    assert models.status_code == 503
