import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, base_url: str, timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        request = Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise OllamaError(f"Ollama returned HTTP {error.code}: {detail[:500]}") from error
        except (URLError, TimeoutError, OSError) as error:
            raise OllamaError(
                f"Cannot reach Ollama at {self.base_url}. Start Ollama and verify the local service is available."
            ) from error
        except json.JSONDecodeError as error:
            raise OllamaError("Ollama returned an invalid JSON response.") from error

    def list_models(self) -> list[str]:
        request = Request(f"{self.base_url}/api/tags", method="GET")
        try:
            with urlopen(request, timeout=10) as response:
                body = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            raise OllamaError(f"Ollama returned HTTP {error.code} while listing models.") from error
        except (URLError, TimeoutError, OSError) as error:
            raise OllamaError(
                f"Cannot reach Ollama at {self.base_url}. Start Ollama to list installed models."
            ) from error
        except json.JSONDecodeError as error:
            raise OllamaError("Ollama returned an invalid model list.") from error
        return sorted(model["name"] for model in body.get("models", []) if isinstance(model.get("name"), str))

    def chat(self, model: str, messages: list[dict], tools: list[dict]) -> dict:
        ollama_messages = []
        for message in messages:
            if message.get("role") == "tool":
                ollama_messages.append(
                    {
                        "role": "tool",
                        "tool_name": message["tool_name"],
                        "content": message["content"],
                    }
                )
            else:
                ollama_messages.append(message)
        return self._post(
            "/api/chat",
            {"model": model, "messages": ollama_messages, "tools": tools, "stream": False},
        )
