import pytest


@pytest.fixture(scope="session", autouse=True)
def isolate_house_config(tmp_path_factory):
    """A local installation must not affect tests or disclose its device inventory."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        directory = tmp_path_factory.mktemp("house_defaults")
        monkeypatch.setenv("HOUSE_CONFIG_PATH", str(directory / "house_config.json"))
        monkeypatch.setenv("ESPHOME_SATELLITES_PATH", str(directory / "esphome_satellites.json"))
        monkeypatch.setenv("MCP_SERVERS_PATH", str(directory / "mcp_servers.json"))
        monkeypatch.delenv("TIMER_CHIME_PATH", raising=False)
        monkeypatch.delenv("CREDENTIALS_DIRECTORY", raising=False)
        yield
