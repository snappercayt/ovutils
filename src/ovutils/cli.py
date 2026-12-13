from __future__ import annotations

import argparse
import importlib
import os
import re
import shutil
import sys
import threading
from pathlib import Path
from typing import Protocol

import uvicorn

from . import __version__
from .config import load_config, save_config
from .engine import ChatEngine
from .model import download_model, resolve_model_name
from .server import create_app


class ChatEngineProtocol(Protocol):
    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        /,
    ) -> str: ...


def terminal_console():
    try:
        rich_console = importlib.import_module("rich.console")
        return rich_console.Console()
    except ImportError:

        class BasicConsole:
            def print(self, *values, **kwargs) -> None:
                text = " ".join(str(value) for value in values)
                text = re.sub(r"\[/?[a-z][a-z ]*\]", "", text)
                print(text)

        return BasicConsole()


def ask(prompt: str, default: str | None = None, password: bool = False) -> str:
    try:
        prompt_module = importlib.import_module("prompt_toolkit")
        prompt_text = f"{prompt.rstrip(': ')}: "
        if password:
            session = prompt_module.PromptSession()
            return session.prompt(
                prompt_text,
                is_password=True,
                default=default or "",
            )
        return prompt_module.prompt(prompt_text, default=default or "")
    except ImportError:
        if default:
            prompt_text = f"{prompt} [{default}]: "
        else:
            prompt_text = f"{prompt}: "
        try:
            return input(prompt_text).strip() or (default or "")
        except EOFError:
            return default or ""


def run_setup() -> None:
    console = terminal_console()
    config = load_config()
    console.print("[bold cyan]ovutils setup[/bold cyan]")

    token = ask(
        "Hugging Face token",
        password=True,
        default=config.hf_token or "",
    ).strip()
    config.hf_token = token or None
    config.default_device = (
        ask(
            "Default OpenVINO device",
            default=config.default_device,
        )
        .strip()
        .upper()
    )
    config.default_host = ask(
        "Default server host",
        default=config.default_host,
    ).strip()
    config.default_port = int(
        ask(
            "Default server port",
            default=str(config.default_port),
        )
    )

    while True:
        alias = ask("Model alias (Enter to finish)", default="")
        if not alias.strip():
            break
        target = ask(f"Hugging Face model ID for '{alias.strip()}'")
        config.aliases[alias.strip()] = target.strip()

    path = save_config(config)
    if config.hf_token:
        os.environ["HF_TOKEN"] = config.hf_token
    console.print(f"[green]Saved[/green] setup to {path}")


def run_export(args: argparse.Namespace) -> None:
    from .exporter import export_model, push_model

    model = resolve_model_name(args.model)
    output = Path(args.output).expanduser().resolve()
    console = terminal_console()
    console.print(f"[bold]Exporting[/bold] [cyan]{model}[/cyan]")
    console.print(f"Output: {output}")
    result = export_model(
        model,
        output,
        task=args.task,
        weight_format=args.weight_format,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        revision=args.revision,
        extra_args=args.export_arg,
    )
    console.print(f"[green]OpenVINO model[/green]: {result}")

    repo_id = args.repo_id
    if repo_id or args.push_to_hub:
        if not repo_id:
            repo_id = model
        config = load_config()
        token = args.token or config.hf_token or os.environ.get("HF_TOKEN")
        url = push_model(
            result,
            repo_id,
            token=token,
            private=args.private,
        )
        console.print(f"[green]Synced[/green]: {url}")


def load_engine(model: str, device: str) -> tuple[ChatEngine, str]:
    model_name = resolve_model_name(model)
    console = terminal_console()
    console.print(
        f"[bold]Loading[/bold] [cyan]{model_name}[/cyan] on [cyan]{device}[/cyan]"
    )
    model_path = download_model(model_name)
    engine = ChatEngine(model_path, device)
    console.print(f"[green]Ready[/green]: {model_path}")
    return engine, model_name


def run_chat(
    model: str,
    device: str,
    max_tokens: int,
    *,
    engine: ChatEngineProtocol | None = None,
    model_name: str | None = None,
) -> None:
    if engine is None:
        engine, model_name = load_engine(model, device)
    elif model_name is None:
        model_name = resolve_model_name(model)
    console = terminal_console()
    console.print(f"[bold cyan]ovutils[/bold cyan] chat · {model_name}")
    console.print("[dim]Type /exit or /quit to leave.[/dim]")
    messages: list[dict[str, str]] = []
    while True:
        try:
            text = ask("You")
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if text.strip().lower() in {"/exit", "/quit", "/bye"}:
            break
        if text.strip() == "/clear":
            messages.clear()
            console.print("[dim]Conversation cleared[/dim]")
            continue
        messages.append({"role": "user", "content": text})
        console.print("[bold magenta]Assistant[/bold magenta]")
        answer = engine.generate(messages, max_tokens)
        try:
            rich_markdown = importlib.import_module("rich.markdown")
            console.print(rich_markdown.Markdown(answer))
        except ImportError:
            console.print(answer)
        messages.append({"role": "assistant", "content": answer})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ovutils",
        description="OpenVINO GenAI CLI chat and OpenAI-compatible server",
    )
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="Start an interactive chat")
    run.add_argument("model", help="Hugging Face model ID or alias")
    run.add_argument("--device", default="CPU")
    run.add_argument("--max-tokens", type=int, default=512)

    serve = sub.add_parser("serve", help="Start an OpenAI-compatible server")
    serve.add_argument("model", help="Hugging Face model ID or alias")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--device", default="CPU")
    serve.add_argument("--max-tokens", type=int, default=512)
    serve.add_argument(
        "--chat",
        action="store_true",
        help="Also open interactive terminal chat using the same model",
    )

    chat = sub.add_parser("chat", help="Alias for run")
    chat.add_argument("model")
    chat.add_argument("--device", default="CPU")
    chat.add_argument("--max-tokens", type=int, default=512)

    setup = sub.add_parser("setup", help="Configure Hugging Face and local defaults")
    setup.add_argument("--non-interactive", action="store_true", help=argparse.SUPPRESS)

    export = sub.add_parser("export", help="Export a Hugging Face model to OpenVINO")
    export.add_argument("model", help="Hugging Face model ID or local alias")
    export.add_argument(
        "-o", "--output", default=".openvino-model", help="Local output directory"
    )
    export.add_argument("--task", default="text-generation-with-past")
    export.add_argument(
        "--weight-format",
        choices=["fp32", "fp16", "int8", "int4"],
        help="OpenVINO model weight format",
    )
    export.add_argument("--device", help="Export-time OpenVINO device hint")
    export.add_argument("--revision")
    export.add_argument("--trust-remote-code", action="store_true")
    export.add_argument(
        "--export-arg",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Pass an additional --KEY VALUE flag to optimum-cli",
    )
    export.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Upload the exported model to Hugging Face",
    )
    export.add_argument("--repo-id", help="Hugging Face destination repository")
    export.add_argument("--private", action="store_true")
    export.add_argument("--token")

    # Positional model shorthand: ovutils lfm2.5
    parser.add_argument("model_shorthand", nargs="?", help=argparse.SUPPRESS)
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    subcommands = {"run", "serve", "chat", "setup", "export"}
    if argv and argv[0] not in subcommands and not argv[0].startswith("-"):
        if "/" in argv[0] and shutil.which("optimum-cli"):
            model = resolve_model_name(argv[0])
            repo_id = model.rstrip("/") + "-openvino"
            export_args = argparse.Namespace(
                model=model,
                output=".openvino-model",
                task="text-generation-with-past",
                weight_format="int4",
                device=None,
                revision=None,
                trust_remote_code=False,
                export_arg=[],
                push_to_hub=True,
                repo_id=repo_id,
                private=False,
                token=None,
            )
            run_export(export_args)
            return
        argv = ["run", *argv]

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in {"run", "chat"}:
        run_chat(args.model, args.device, args.max_tokens)
    elif args.command == "setup":
        run_setup()
    elif args.command == "serve":
        engine, model_name = load_engine(args.model, args.device)
        app = create_app(engine, model_name)
        if args.chat:
            server = uvicorn.Server(
                uvicorn.Config(
                    app,
                    host=args.host,
                    port=args.port,
                    log_level="info",
                )
            )
            server_thread = threading.Thread(
                target=server.run,
                name="ovutils-api",
                daemon=True,
            )
            server_thread.start()
            terminal_console().print(
                f"[green]API[/green]: http://{args.host}:{args.port}/v1"
            )
            run_chat(
                args.model,
                args.device,
                args.max_tokens,
                engine=engine,
                model_name=model_name,
            )
        else:
            uvicorn.run(
                app,
                host=args.host,
                port=args.port,
                log_level="info",
            )
    elif args.command == "export":
        run_export(args)
    elif args.model_shorthand:
        if "/" in args.model_shorthand and shutil.which("optimum-cli"):
            model = resolve_model_name(args.model_shorthand)
            repo_id = model.rstrip("/") + "-openvino"
            export_args = argparse.Namespace(
                model=args.model_shorthand,
                output=".openvino-model",
                task="text-generation-with-past",
                weight_format="int4",
                device=None,
                revision=None,
                trust_remote_code=False,
                export_arg=[],
                push_to_hub=True,
                repo_id=repo_id,
                private=False,
                token=None,
            )
            run_export(export_args)
        else:
            run_chat(args.model_shorthand, args.device, args.max_tokens)
    else:
        parser.print_help()
