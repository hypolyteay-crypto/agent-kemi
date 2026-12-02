import json

from agent_kemi.store import Store


TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search the user's locally imported documents. Use this to answer questions about their files.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Words or a phrase to search for"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_memory",
            "description": "Search facts the user previously approved saving as local memory.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "description": "Propose saving a concise, useful fact to durable local memory. This requires user approval.",
            "parameters": {
                "type": "object",
                "properties": {"content": {"type": "string", "description": "One concise fact to remember"}},
                "required": ["content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_note",
            "description": "Propose a Markdown note in the app-managed notes folder. The user must approve it before it is written.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "Short note title"},
                    "content": {"type": "string", "description": "Markdown note contents"},
                },
                "required": ["filename", "content"],
                "additionalProperties": False,
            },
        },
    },
]


class AgentTools:
    def __init__(self, store: Store):
        self.store = store

    def dispatch(self, name: str, arguments: dict) -> tuple[dict, dict | None]:
        if not isinstance(arguments, dict):
            raise ValueError(f"{name} arguments must be a JSON object.")
        if name in {"search_documents", "search_memory"}:
            query = arguments.get("query")
            if not isinstance(query, str) or not query.strip() or len(query) > 500:
                raise ValueError(f"{name} requires a query of 1 to 500 characters.")
            if name == "search_documents":
                results = self.store.search_documents(query)
                return {"results": results, "count": len(results)}, None
            results = self.store.search_memories(query)
            return {"results": results, "count": len(results)}, None
        if name == "save_memory":
            content = arguments.get("content")
            if not isinstance(content, str):
                raise ValueError("save_memory requires string content.")
            action = self.store.prepare_memory(content)
            return {"status": "awaiting_user_approval", "action_id": action["id"]}, action
        if name == "create_note":
            filename = arguments.get("filename")
            content = arguments.get("content")
            if not isinstance(filename, str) or not isinstance(content, str):
                raise ValueError("create_note requires a filename and string content.")
            action = self.store.prepare_note(filename, content)
            return {"status": "awaiting_user_approval", "action_id": action["id"]}, action
        raise ValueError(f"Unknown tool: {name}")

    @staticmethod
    def parse_arguments(value) -> dict:
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError as error:
                raise ValueError("Tool arguments are not valid JSON.") from error
        if not isinstance(value, dict):
            raise ValueError("Tool arguments must be a JSON object.")
        return value
