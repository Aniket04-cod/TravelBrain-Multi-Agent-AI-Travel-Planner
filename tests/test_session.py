import pytest

from src.config import session, settings


@pytest.fixture
def no_env_keys(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", None)
    monkeypatch.setattr(settings, "DATABASE_URL", None)


def test_postgres_mode_requires_a_database(no_env_keys, monkeypatch):
    monkeypatch.setattr(settings, "CHECKPOINTER", "postgres")

    with session.use_credentials(session.Credentials(groq_api_key="gsk")):
        status = session.credential_status()

        with pytest.raises(session.MissingCredentialsError) as error:
            session.require("GROQ_API_KEY", "DATABASE_URL")

    assert status["missing"] == ["DATABASE_URL"]
    assert error.value.missing == ["DATABASE_URL"]


def test_memory_mode_needs_only_the_llm_key(no_env_keys, monkeypatch):
    monkeypatch.setattr(settings, "CHECKPOINTER", "memory")

    with session.use_credentials(session.Credentials(groq_api_key="gsk")):
        status = session.credential_status()
        session.require("GROQ_API_KEY", "DATABASE_URL")  # does not raise

    assert status["ready"] is True
