import json

from ovutils.config import Config, load_config, save_config


def test_config_round_trip(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OVUTILS_CONFIG_DIR", str(tmp_path))
    config = Config(
        hf_token="secret",
        api_token="api-secret",
        aliases={"mini": "OpenBMB/MiniCPM5-2B"},
        default_device="GPU",
        request_timeout=60,
        concurrency_limit=2,
    )
    path = save_config(config)
    assert path.stat().st_mode & 0o777 == 0o600
    loaded = load_config()
    assert loaded.hf_token == "secret"
    assert loaded.api_token == "api-secret"
    assert loaded.request_timeout == 60
    assert loaded.concurrency_limit == 2
    assert loaded.aliases["mini"] == "OpenBMB/MiniCPM5-2B"
    assert json.loads(path.read_text())["default_device"] == "GPU"
