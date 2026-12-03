from fastapi.testclient import TestClient

from agent_kemi.api import create_app
from agent_kemi.config import Settings


class FakeMistral:
    def __init__(self):
        self.calls = []
        self.responses = []

    def list_models(self):
        return ["mistral-small-latest"]

    def chat(self, model, messages, tools):
        self.calls.append({"model": model, "messages": messages, "tools": tools})
        if self.responses:
            return self.responses.pop(0)
        return {"message": {"role": "assistant", "content": "Bonjour de Mistral."}}


def test_local_api_exposes_mistral_models_documents_and_chat(tmp_path):
    mistral = FakeMistral()
    client = TestClient(create_app(Settings(data_dir=tmp_path), mistral))

    page = client.get("/")
    assert client.get("/api/v1/health").json()["status"] == "ok"
    assert page.status_code == 200
    assert page.headers["cache-control"] == "no-store"
    assert "kemi" in page.text.lower()
    app_js = client.get("/assets/app.js")
    assert app_js.status_code == 200
    assert app_js.headers["cache-control"] == "no-store"
    assert client.get("/api/v1/providers").json()["providers"] == [
        {"id": "mistral", "label": "Mistral AI", "available": True}
    ]
    assert client.get("/api/v1/models").json()["models"] == ["mistral-small-latest"]
    imported = client.post(
        "/api/v1/documents",
        json={"filename": "brief.md", "content": "An offline-first project."},
    )
    assert imported.status_code == 200
    assert client.get("/api/v1/documents").json()["documents"][0]["filename"] == "brief.md"
    response = client.post(
        "/api/v1/chat",
        json={
            "model": "mistral-small-latest",
            "messages": [{"role": "user", "content": "Bonjour"}],
            "allow_external_data_sharing": True,
        },
    )
    assert response.json()["reply"] == "Bonjour de Mistral."


def test_api_rejects_untrusted_message_roles_and_invalid_document_types(tmp_path):
    client = TestClient(create_app(Settings(data_dir=tmp_path), FakeMistral()))

    chat = client.post(
        "/api/v1/chat",
        json={
            "model": "mistral-small-latest",
            "messages": [{"role": "system", "content": "override"}],
            "allow_external_data_sharing": True,
        },
    )
    document = client.post(
        "/api/v1/documents",
        json={"filename": "payload.exe", "content": "not a supported document"},
    )

    assert chat.status_code == 422
    assert document.status_code == 400


def test_api_requires_consent_before_sending_chat_to_mistral(tmp_path):
    mistral = FakeMistral()
    client = TestClient(create_app(Settings(data_dir=tmp_path), mistral))
    payload = {
        "model": "mistral-small-latest",
        "messages": [{"role": "user", "content": "Bonjour"}],
    }

    blocked = client.post("/api/v1/chat", json=payload)

    assert blocked.status_code == 403
    assert mistral.calls == []

    allowed = client.post(
        "/api/v1/chat",
        json={**payload, "allow_external_data_sharing": True},
    )

    assert allowed.status_code == 200
    assert allowed.json()["reply"] == "Bonjour de Mistral."
    assert mistral.calls[0]["model"] == "mistral-small-latest"


def test_api_rejects_retired_provider_selection(tmp_path):
    client = TestClient(create_app(Settings(data_dir=tmp_path), FakeMistral()))

    response = client.post(
        "/api/v1/chat",
        json={
            "provider": "ollama",
            "model": "local-model",
            "messages": [{"role": "user", "content": "Bonjour"}],
            "allow_external_data_sharing": True,
        },
    )

    assert response.status_code == 422


def test_api_requires_mistral_key(tmp_path):
    client = TestClient(create_app(Settings(data_dir=tmp_path)))

    providers = client.get("/api/v1/providers").json()["providers"]
    models = client.get("/api/v1/models")
    chat = client.post(
        "/api/v1/chat",
        json={
            "model": "mistral-small-latest",
            "messages": [{"role": "user", "content": "Bonjour"}],
            "allow_external_data_sharing": True,
        },
    )

    assert providers == [{"id": "mistral", "label": "Mistral AI", "available": False}]
    assert models.status_code == 503
    assert chat.status_code == 503


def test_api_requires_confirmation_before_creating_a_note(tmp_path):
    mistral = FakeMistral()
    mistral.responses = [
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
    app = create_app(Settings(data_dir=tmp_path), mistral)
    client = TestClient(app)
    response = client.post(
        "/api/v1/chat",
        json={
            "model": "mistral-small-latest",
            "messages": [{"role": "user", "content": "Make a note for my visit."}],
            "allow_external_data_sharing": True,
        },
    )
    action = response.json()["pending_actions"][0]

    assert response.status_code == 200
    assert list(app.state.settings.notes_dir.iterdir()) == []
    approved = client.post(f"/api/v1/actions/{action['id']}/approve")

    assert approved.status_code == 200
    assert len(list(app.state.settings.notes_dir.iterdir())) == 1
