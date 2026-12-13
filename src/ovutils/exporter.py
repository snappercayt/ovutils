from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path

from huggingface_hub import HfApi


def export_model(
    model: str,
    output: Path,
    *,
    task: str = "text-generation-with-past",
    weight_format: str | None = None,
    device: str | None = None,
    trust_remote_code: bool = False,
    revision: str | None = None,
    extra_args: Iterable[str] = (),
) -> Path:
    extra_args = list(extra_args)
    for argument in extra_args:
        if "=" not in argument:
            raise ValueError(
                f"Extra OpenVINO export flag must use KEY=VALUE: {argument}"
            )

    optimum = shutil.which("optimum-cli")
    if optimum is None:
        raise RuntimeError(
            "Export extra is missing. Run with: uvx 'ovutils[export]' setup"
        )

    output.mkdir(parents=True, exist_ok=True)
    command = [
        optimum,
        "export",
        "openvino",
        "--model",
        model,
        "--task",
        task,
    ]
    if weight_format:
        command.extend(["--weight-format", weight_format])
    if device:
        command.extend(["--device", device])
    if trust_remote_code:
        command.append("--trust-remote-code")
    if revision:
        command.extend(["--revision", revision])
    for argument in extra_args:
        key, value = argument.split("=", 1)
        command.extend([f"--{key.lstrip('-')}", value])
    command.append(str(output))

    subprocess.run(command, check=True)
    return output


def push_model(
    output: Path,
    repo_id: str,
    *,
    token: str | None = None,
    private: bool = False,
) -> str:
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, private=private, exist_ok=True, token=token)
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(output),
        repo_type="model",
        token=token,
    )
    return f"https://huggingface.co/{repo_id}"
