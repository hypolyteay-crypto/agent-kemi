from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent_kemi.agent import AgentLoopLimitError, AgentRunner
from agent_kemi.config import Settings
from agent_kemi.ollama import OllamaClient, OllamaError
from agent_kemi.openai import OpenAIClient, OpenAIError
from agent_kemi.store import Store
from agent_kemi.tools import AgentTools


class Message(BaseModel):
    role: str
    content: str = Field(min_length=1, max_length=10_000)


class ChatRequest(BaseModel):
    provider: Literal["ollama", "openai"] = "ollama"
    model: str = Field(min_length=1, max_length=160)
    messages: list[Message] = Field(min_length=1, max_length=30)
    allow_openai_data_sharing: bool = False


class ImportDocumentRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content: str


def create_app(
    settings: Settings | None = None,
    ollama: OllamaClient | None = None,
    openai: OpenAIClient | None = None,
) -> FastAPI:
    settings = settings or Settings.from_environment()
    store = Store(settings)
    client = ollama or OllamaClient(settings.ollama_url)
    gpt_client = openai or (OpenAIClient(settings.openai_api_key) if settings.openai_api_key else None)
    tools = AgentTools(store)
    app = FastAPI(title="AGENT KEMI", docs_url=None, redoc_url=None)
    web_dir = Path(__file__).parent.parent / "web"
    app.mount("/assets", StaticFiles(directory=web_dir), name="assets")
    app.state.settings = settings
    app.state.store = store
    app.state.ollama = client
    app.state.openai = gpt_client

    @app.get("/")
    def index():
        return FileResponse(web_dir / "index.html")

    @app.get("/api/v1/health")
    def health():
        return {"status": "ok", "service": "AGENT KEMI"}

    @app.get("/api/v1/models")
    def models(provider: Literal["ollama", "openai"] = Query(default="ollama")):
        if provider == "openai":
            if not gpt_client:
                raise HTTPException(
                    status_code=503,
                    detail="OpenAI is not configured. Set OPENAI_API_KEY to enable GPT.",
                )
            try:
                return {"models": gpt_client.list_models()}
            except OpenAIError as error:
                raise HTTPException(status_code=502, detail=str(error)) from error
        try:
            return {"models": client.list_models()}
        except OllamaError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.get("/api/v1/providers")
    def providers():
        return {
            "providers": [
                {"id": "ollama", "label": "Ollama local", "available": True},
                {"id": "openai", "label": "GPT via OpenAI", "available": bool(gpt_client)},
            ]
        }

    @app.get("/api/v1/documents")
    def documents():
        return {"documents": store.list_documents()}

    @app.get("/api/v1/actions/pending")
    def pending_actions():
        return {"actions": store.list_pending_actions()}

    @app.post("/api/v1/documents")
    def import_document(request: ImportDocumentRequest):
        try:
            document = store.add_document(request.filename, request.content)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"document": document}

    @app.post("/api/v1/chat")
    def chat(request: ChatRequest):
        messages = [message.model_dump() for message in request.messages]
        if any(message["role"] not in {"user", "assistant"} for message in messages):
            raise HTTPException(status_code=422, detail="Only user and assistant messages are accepted.")
        if request.provider == "openai":
            if not request.allow_openai_data_sharing:
                raise HTTPException(
                    status_code=403,
                    detail="Confirm that you allow this conversation and any retrieved local content to be sent to OpenAI.",
                )
            if not gpt_client:
                raise HTTPException(
                    status_code=503,
                    detail="OpenAI is not configured. Set OPENAI_API_KEY to enable GPT.",
                )
            provider = gpt_client
        else:
            provider = client
        runner = AgentRunner(provider, tools, max_steps=settings.max_agent_steps)
        try:
            return runner.run(request.model, messages)
        except AgentLoopLimitError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        except OllamaError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except OpenAIError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error

    @app.post("/api/v1/actions/{action_id}/approve")
    def approve_action(action_id: str):
        try:
            return store.approve_action(action_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @app.post("/api/v1/actions/{action_id}/reject")
    def reject_action(action_id: str):
        try:
            return store.reject_action(action_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    return app
