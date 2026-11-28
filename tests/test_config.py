"""Unit tests for Phase 1 application configuration."""

from pathlib import Path

from pydantic import ValidationError
import pytest

from zeroclash.config import Settings


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify safe local-first defaults without GCP or Gemini credentials."""
    monkeypatch.chdir(tmp_path)
    for env_var in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_FALLBACK_MODEL",
        "AGENT_EXECUTION_MODE",
        "GCP_PROJECT_ID",
        "ZEROCLASH_STORAGE",
        "ZEROCLASH_LOCAL_DB_PATH",
        "MAX_GEMINI_CALLS_PER_SESSION",
        "DEMO_ACCESS_CODE",
    ):
        monkeypatch.delenv(env_var, raising=False)

    settings = Settings(_env_file=None)

    assert settings.gemini_api_key == ""
    assert settings.gemini_model == "gemini-4-hydrogen"
    assert settings.gemini_fallback_model == ""
    assert settings.agent_execution_mode == "autonomous"
    assert Settings(_env_file=None, gemini_model="   ").gemini_model == "gemini-4-hydrogen"
    assert Settings(_env_file=None, agent_execution_mode="approval").agent_execution_mode == "approval"
    assert settings.gcp_project_id == ""
    assert settings.zeroclash_storage == "local"
    assert settings.zeroclash_local_db_path == Path("data/schedule_store.json")
    assert settings.max_gemini_calls_per_session == 25
    assert settings.demo_access_code == ""
    assert settings.has_gemini_key is False
    assert settings.requires_demo_access_code is False
    assert settings.is_demo_authorized(None) is True


def test_settings_strips_newlines_and_masks_secrets() -> None:
    """Verify trailing newlines from Secret Manager/PowerShell are stripped and secrets stay hidden."""
    settings = Settings(
        _env_file=None,
        gemini_api_key="  test-api-key-123\r\n",
        gemini_model=" gemini-4-hydrogen \n",
        gemini_fallback_model=" gemini-3.8-flash \r\n",
        demo_access_code=" judge-2026\r\n",
    )

    assert settings.gemini_api_key == "test-api-key-123"
    assert settings.gemini_model == "gemini-4-hydrogen"
    assert settings.gemini_fallback_model == "gemini-3.8-flash"
    assert settings.demo_access_code == "judge-2026"
    assert settings.has_gemini_key is True
    assert settings.requires_demo_access_code is True

    rendered = repr(settings)
    assert "test-api-key-123" not in rendered
    assert "judge-2026" not in rendered


def test_demo_access_code_verification() -> None:
    """Verify constant-time demo access code validation when configured."""
    settings = Settings(_env_file=None, demo_access_code="cs-demo-99")

    assert settings.is_demo_authorized(None) is False
    assert settings.is_demo_authorized("wrong") is False
    assert settings.is_demo_authorized(" cs-demo-99 ") is True


def test_invalid_settings_rejected() -> None:
    """Verify invalid storage backend or non-positive rate limit fails validation."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, zeroclash_storage="invalid_backend")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_gemini_calls_per_session=0)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, agent_execution_mode="unsafe_mode")  # type: ignore[arg-type]


def test_example_env_configures_hydrogen_primary_and_flash_backup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `.env.example` configures gemini-4-hydrogen primary, gemini-3.8-flash fallback, autonomous default, and 25 calls."""
    for env_var in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_FALLBACK_MODEL",
        "AGENT_EXECUTION_MODE",
        "MAX_GEMINI_CALLS_PER_SESSION",
    ):
        monkeypatch.delenv(env_var, raising=False)

    env_example = Path(__file__).resolve().parents[1] / ".env.example"
    settings = Settings(_env_file=env_example)
    assert settings.gemini_model == "gemini-4-hydrogen"
    assert settings.gemini_fallback_model == "gemini-3.8-flash"
    assert settings.agent_execution_mode == "autonomous"
    assert settings.max_gemini_calls_per_session == 25
