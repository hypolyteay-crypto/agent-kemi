from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    ollama_url: str = "http://127.0.0.1:11434"
    max_document_bytes: int = 500_000
    max_agent_steps: int = 5
    openai_api_key: str | None = None

    @property
    def database_path(self) -> Path:
        return self.data_dir / "agent-kemi.sqlite3"

    @property
    def notes_dir(self) -> Path:
        return self.data_dir / "notes"

    @classmethod
    def from_environment(cls) -> "Settings":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
        return cls(
            data_dir=Path(os.environ.get("AGENT_KEMI_DATA_DIR", base / "AgentKemi")),
            openai_api_key=os.environ.get("OPENAI_API_KEY"),
        )
