import json
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


class GoogleAIError(RuntimeError):
    pass


class GoogleAIClient:
    def __init__(self, api_key: str, timeout: int = 60):
        self.api_key = api_key
        self.timeout = timeout
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = Request(
            f"{self.base_url}{path}",
            data=body,
            headers={
                "x-goog-api-key": self.api_key,
                "Content-Type": "application/json",
            },
            method=method,
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            try:
                message = json.loads(detail).get("error", {}).get("message", detail)
            except json.JSONDecodeError:
                message = detail
            raise GoogleAIError(f"Google AI returned HTTP {error.code}: {str(message)[:500]}") from error
        except (URLError, TimeoutError, OSError) as error:
            raise GoogleAIError("Could not reach the Google AI API.") from error
        except json.JSONDecodeError as error:
            raise GoogleAIError("Google AI returned an invalid JSON response.") from error

    def list_models(self) -> list[str]:
        response = self._request("GET", "/models?pageSize=1000")
        models = response.get("models")
        if not isinstance(models, list):
            raise GoogleAIError("Google AI returned an invalid model list.")
        chat_models = []
        for model in models:
            if not isinstance(model, dict) or not isinstance(model.get("name"), str):
                continue
            name = model["name"].removeprefix("models/")
            methods = model.get("supportedGenerationMethods")
            if not isinstance(methods, list) or "generateContent" not in methods:
                continue
            lowered = name.lower()
            if not name.startswith("gemini-"):
                continue
            if any(
                marker in lowered
                for marker in (
                    "computer-use",
                    "image",
                    "tts",
                    "transcribe",
                    "robotics",
                    "omni",
                    "embedding",
                    "customtools",
                )
            ):
                continue
            if "preview" in lowered and not lowered.startswith("gemini-flash") and not lowered.startswith("gemini-pro"):
                continue
            chat_models.append(name)

        preferred = [
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.5-flash-lite",
            "gemini-flash-latest",
            "gemini-pro-latest",
            "gemini-flash-lite-latest",
        ]
        ordered = [name for name in preferred if name in chat_models]
        ordered.extend(sorted(name for name in chat_models if name not in ordered))
        return ordered

    @staticmethod
    def _tool_declarations(tools: list[dict]) -> list[dict]:
        def schema_without_unsupported_keys(schema):
            if isinstance(schema, list):
                return [schema_without_unsupported_keys(item) for item in schema]
            if not isinstance(schema, dict):
                return schema
            return {
                key: schema_without_unsupported_keys(value)
                for key, value in schema.items()
                if key != "additionalProperties"
            }

        declarations = []
        for tool in tools:
            function = tool.get("function")
            if isinstance(function, dict):
                declaration = dict(function)
                if isinstance(declaration.get("parameters"), dict):
                    declaration["parameters"] = schema_without_unsupported_keys(
                        declaration["parameters"]
                    )
                declarations.append(declaration)
        return declarations

    @staticmethod
    def _contents(messages: list[dict]) -> tuple[dict | None, list[dict]]:
        system_instruction = None
        contents = []
        pending_function_responses = []

        def flush_function_responses():
            if pending_function_responses:
                contents.append(
                    {
                        "role": "user",
                        "parts": [{"functionResponse": response} for response in pending_function_responses],
                    }
                )
                pending_function_responses.clear()

        for message in messages:
            role = message.get("role")
            if role == "system":
                system_instruction = {"parts": [{"text": message["content"]}]}
            elif role == "tool":
                try:
                    result = json.loads(message["content"])
                except (KeyError, json.JSONDecodeError) as error:
                    raise GoogleAIError("The agent produced an invalid tool response.") from error
                pending_function_responses.append(
                    {
                        "name": message["tool_name"],
                        "response": result,
                    }
                )
            elif role in {"user", "assistant"}:
                flush_function_responses()
                parts = []
                content = message.get("content")
                if isinstance(content, str) and content:
                    parts.append({"text": content})
                for call in message.get("tool_calls") or []:
                    function = call.get("function", {})
                    arguments = function.get("arguments", {})
                    if isinstance(arguments, str):
                        try:
                            arguments = json.loads(arguments)
                        except json.JSONDecodeError as error:
                            raise GoogleAIError("The agent produced invalid function arguments.") from error
                    parts.append(
                        {
                            "functionCall": {
                                "name": function["name"],
                                "args": arguments,
                            }
                        }
                    )
                if parts:
                    contents.append(
                        {
                            "role": "model" if role == "assistant" else "user",
                            "parts": parts,
                        }
                    )
            else:
                raise GoogleAIError("The agent produced a message with an unsupported role.")
        flush_function_responses()
        return system_instruction, contents

    def chat(self, model: str, messages: list[dict], tools: list[dict]) -> dict:
        system_instruction, contents = self._contents(messages)
        payload = {"contents": contents}
        if system_instruction:
            payload["systemInstruction"] = system_instruction
        declarations = self._tool_declarations(tools)
        if declarations:
            payload["tools"] = [{"functionDeclarations": declarations}]
        response = self._request(
            "POST",
            f"/models/{quote(model, safe='')}:generateContent",
            payload,
        )
        candidates = response.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise GoogleAIError("Google AI returned no assistant response.")
        content = candidates[0].get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            raise GoogleAIError("Google AI returned an invalid assistant response.")
        text = []
        tool_calls = []
        for index, part in enumerate(parts):
            if isinstance(part.get("text"), str):
                text.append(part["text"])
            function_call = part.get("functionCall")
            if isinstance(function_call, dict) and isinstance(function_call.get("name"), str):
                tool_calls.append(
                    {
                        "id": f"google-call-{index}",
                        "type": "function",
                        "function": {
                            "name": function_call["name"],
                            "arguments": function_call.get("args", {}),
                        },
                    }
                )
        return {
            "message": {
                "role": "assistant",
                "content": "".join(text),
                "tool_calls": tool_calls,
            }
        }
