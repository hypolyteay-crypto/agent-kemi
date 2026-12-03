import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class MistralError(RuntimeError):
    pass


class MistralClient:
    def __init__(self, api_key: str, timeout: int = 60):
        self.api_key = api_key
        self.timeout = timeout
        self.base_url = "https://api.mistral.ai/v1"

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = Request(
            f"{self.base_url}{path}",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method=method,
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise MistralError(f"Mistral returned HTTP {error.code}: {detail[:500]}") from error
        except (URLError, TimeoutError, OSError) as error:
            raise MistralError("Could not reach the Mistral API.") from error
        except json.JSONDecodeError as error:
            raise MistralError("Mistral returned an invalid JSON response.") from error

    def list_models(self) -> list[str]:
        response = self._request("GET", "/models")
        models = response.get("data")
        if not isinstance(models, list):
            raise MistralError("Mistral returned an invalid model list.")
        prefixes = (
            "mistral-",
            "open-mistral-",
            "open-mixtral-",
            "ministral-",
            "magistral-",
            "codestral-",
            "pixtral-",
            "devstral-",
            "voxtral-",
        )
        return sorted(
            model["id"]
            for model in models
            if isinstance(model, dict)
            and isinstance(model.get("id"), str)
            and model["id"].startswith(prefixes)
            and "embed" not in model["id"].lower()
        )

    def chat(self, model: str, messages: list[dict], tools: list[dict]) -> dict:
        request_messages = []
        for message in messages:
            if message.get("role") == "tool":
                request_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": message.get("tool_call_id"),
                        "content": message["content"],
                    }
                )
            else:
                request_messages.append(message)
        response = self._request(
            "POST",
            "/chat/completions",
            {"model": model, "messages": request_messages, "tools": tools},
        )
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0].get("message"), dict):
            raise MistralError("Mistral returned a response without an assistant message.")
        assistant = choices[0]["message"]
        return {
            "message": {
                "role": "assistant",
                "content": assistant.get("content") or "",
                "tool_calls": assistant.get("tool_calls") or [],
            }
        }
