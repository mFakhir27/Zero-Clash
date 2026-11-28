"""Application configuration loaded from environment variables and `.env`."""

from functools import lru_cache
import hmac
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

AgentExecutionMode = Literal["autonomous", "approval"]


class Settings(BaseSettings):
    """Typed runtime settings for ZeroClash."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = Field(default="", repr=False)
    gemini_model: str = Field(default="gemini-4-hydrogen")
    gemini_fallback_model: str = Field(default="")
    agent_execution_mode: AgentExecutionMode = Field(default="autonomous")
    gcp_project_id: str = Field(default="")
    zeroclash_storage: Literal["local", "firestore"] = Field(default="local")
    zeroclash_local_db_path: Path = Field(default=Path("data/schedule_store.json"))
    max_gemini_calls_per_session: int = Field(default=25, ge=1)
    demo_access_code: str = Field(default="", repr=False)

    @field_validator(
        "gemini_api_key",
        "gemini_model",
        "gemini_fallback_model",
        "agent_execution_mode",
        "gcp_project_id",
        "demo_access_code",
        mode="before",
    )
    @classmethod
    def _strip_secret_whitespace(cls, value: object) -> str:
        """Strip whitespace and trailing newlines from string settings."""
        if value is None:
            return ""
        return str(value).strip()

    @field_validator("gemini_model")
    @classmethod
    def _require_non_empty_model(cls, value: str) -> str:
        """Ensure GEMINI_MODEL falls back safely if blank in environment."""
        return value or "gemini-4-hydrogen"

    @property
    def has_gemini_key(self) -> bool:
        """Return True when a Gemini Developer API key is configured."""
        return bool(self.gemini_api_key)

    @property
    def requires_demo_access_code(self) -> bool:
        """Return True when an optional demo access code is configured."""
        return bool(self.demo_access_code)

    def is_demo_authorized(self, submitted_code: str | None) -> bool:
        """Verify submitted demo access code using constant-time comparison."""
        if not self.requires_demo_access_code:
            return True
        if submitted_code is None:
            return False
        return hmac.compare_digest(submitted_code.strip(), self.demo_access_code)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
