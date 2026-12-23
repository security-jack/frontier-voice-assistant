import pytest


@pytest.fixture(scope="session", autouse=True)
def isolate_house_config(tmp_path_factory):
    """A local installation must not affect tests or disclose its device inventory."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("HOUSE_CONFIG_PATH", str(tmp_path_factory.mktemp("house_defaults") / "house_config.json"))
        yield
