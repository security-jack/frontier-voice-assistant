from pathlib import Path

import pytest

from ha_voice.config import Settings


@pytest.fixture(scope="session", autouse=True)
def isolate_runtime_data(tmp_path_factory):
    """Keep default runtime reads and writes out of the local installation."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        directory = tmp_path_factory.mktemp("runtime_defaults")
        for name, field in Settings.model_fields.items():
            default = field.default
            if isinstance(default, Path) and default.is_relative_to("data"):
                monkeypatch.setenv(name.upper(), str(directory / default.relative_to("data")))
        monkeypatch.delenv("TIMER_CHIME_PATH", raising=False)
        monkeypatch.delenv("CREDENTIALS_DIRECTORY", raising=False)
        yield
