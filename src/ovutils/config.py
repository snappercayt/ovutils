from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    hf_token: str | None = None
    api_token: str | None = None
    aliases: dict[str, str] = field(default_factory=dict)
    default_device: str = "CPU"
    default_host: str = "127.0.0.1"
    default_port: int = 8000
    request_timeout: float = 300.0
    concurrency_limit: int = 1


def config_dir() -> Path:
    custom = os.environ.get("OVUTILS_CONFIG_DIR")
    if custom:
        return Path(custom).expanduser()
    if os.name == "nt":
        app_data = os.environ.get("APPDATA")
        if app_data:
            return Path(app_data).expanduser() / "ovutils"
    root = os.environ.get("XDG_CONFIG_HOME")
    if root:
        return Path(root).expanduser() / "ovutils"
    return Path.home() / ".config" / "ovutils"


def config_path() -> Path:
    return config_dir() / "config.json"


def load_config() -> Config:
    path = config_path()
    if not path.is_file():
        return Config()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return Config()
    aliases = data.get("aliases")
    return Config(
        hf_token=data.get("hf_token"),
        api_token=data.get("api_token"),
        aliases=aliases if isinstance(aliases, dict) else {},
        default_device=data.get("default_device", "CPU"),
        default_host=data.get("default_host", "127.0.0.1"),
        default_port=int(data.get("default_port", 8000)),
        request_timeout=float(data.get("request_timeout", 300.0)),
        concurrency_limit=int(data.get("concurrency_limit", 1)),
    )


def save_config(config: Config) -> Path:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "hf_token": config.hf_token,
                "api_token": config.api_token,
                "aliases": config.aliases,
                "default_device": config.default_device,
                "default_host": config.default_host,
                "default_port": config.default_port,
                "request_timeout": config.request_timeout,
                "concurrency_limit": config.concurrency_limit,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    path.chmod(0o600)
    return path
