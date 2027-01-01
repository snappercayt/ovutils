from __future__ import annotations

import argparse
import importlib
import ipaddress
import math
import os
import re
import shutil
import sys
import threading
from pathlib import Path

import uvicorn

from . import __version__
from .config import load_config, save_config
from .engine import (
    ChatEngineProtocol,
    create_engine,
    discover_devices,
    validate_backend_dependencies,
)
from .model import (
    download_model,
    download_onnx_model,
    resolve_model_name,
    search_models,
)
from .server import create_app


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


def is_loopback_host(host: str) -> bool:
    normalized = host.strip().lower().strip("[]")
    if normalized == "localhost":
        return True
    try:
        address = ipaddress.ip_address(normalized)
        return address.is_loopback
    except ValueError:
        return False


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
    api_token = ask(
        "API Bearer token",
        password=True,
        default=config.api_token or "",
    ).strip()
    config.api_token = api_token or None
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
    config.request_timeout = float(
        ask(
            "Request timeout seconds",
            default=str(config.request_timeout),
        )
    )
    config.concurrency_limit = int(
        ask(
            "Maximum concurrent API requests",
            default=str(config.concurrency_limit),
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
    if config.api_token:
        os.environ["OVUTILS_API_TOKEN"] = config.api_token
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


def load_engine(
    model: str,
    device: str,
    *,
    backend: str = "openvino",
    revision: str | None = None,
    token: str | None = None,
) -> tuple[ChatEngineProtocol, str]:
    model_name = resolve_model_name(model)
    console = terminal_console()
    console.print(
        f"[bold]Loading[/bold] [cyan]{model_name}[/cyan] "
        f"with [cyan]{backend}[/cyan] on [cyan]{device}[/cyan]"
    )
    if backend.lower() == "iree":
        validate_backend_dependencies("iree")
        model_path = download_onnx_model(
            model_name,
            revision=revision,
            token=token,
        )
    elif backend.lower() == "auto":
        from .compatibility import find_profile, inspect_model

        profile_candidate = find_profile(model_name, inspect_model(model_name, model_name))
        normalized_device = device.strip().lower()
        iree_profile = (
            profile_candidate is not None
            and profile_candidate.engine == "iree"
            and normalized_device in {"vulkan", "rx7600", "7600", "gfx1102"}
        )
        if iree_profile:
            validate_backend_dependencies("iree")
            model_path = download_onnx_model(
                model_name,
                revision=revision,
                token=token,
            )
            backend = "iree"
        else:
            model_path = download_model(model_name, revision=revision, token=token)
            backend = "openvino"
    elif backend.lower() == "openvino":
        validate_backend_dependencies("openvino")
        model_path = download_model(model_name, revision=revision, token=token)
    engine = create_engine(
        model_path,
        device,
        backend=backend,
        model_id=model_name,
    )
    console.print(f"[green]Ready[/green]: {model_path}")
    return engine, model_name


def run_chat(
    model: str,
    device: str,
    max_tokens: int,
    *,
    backend: str = "openvino",
    engine: ChatEngineProtocol | None = None,
    model_name: str | None = None,
    api_host: str | None = None,
    api_port: int | None = None,
    revision: str | None = None,
    token: str | None = None,
) -> None:
    if engine is None:
        engine, model_name = load_engine(
            model,
            device,
            backend=backend,
            revision=revision,
            token=token,
        )
    elif model_name is None:
        model_name = resolve_model_name(model)
    console = terminal_console()
    console.print(f"[bold cyan]ovutils[/bold cyan] chat · {model_name}")
    console.print(
        "[dim]Type /help for commands, or /exit or /quit to leave.[/dim]"
    )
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
        command = text.strip()
        if command == "/help":
            console.print(
                "[dim]/status  model and server status\n"
                "/devices  available OpenVINO devices\n"
                "/search <query>  search Hugging Face models\n"
                "/clear  clear chat history\n"
                "/exit  leave chat[/dim]"
            )
            continue
        if command == "/status":
            endpoint = (
                f"http://{api_host}:{api_port}"
                if api_host and api_port
                else "not started"
            )
            console.print(
                f"[dim]Model: {model_name}\n"
                f"Device: {device}\n"
                f"Server: {endpoint}\n"
                f"Max tokens: {max_tokens}[/dim]"
            )
            continue
        if command == "/devices":
            devices = discover_devices()
            if devices:
                lines = []
                for device_info in devices:
                    detail = f" - {device_info.full_name}" if device_info.full_name else ""
                    capabilities = (
                        f" [{', '.join(device_info.optimization_capabilities)}]"
                        if device_info.optimization_capabilities
                        else ""
                    )
                    lines.append(
                        f"{device_info.name}{detail}{capabilities} "
                        f"(use --device {device_info.name})"
                    )
                console.print("[dim]Compatible local devices:\n" + "\n".join(lines) + "[/dim]")
            else:
                console.print(
                    "[dim]No compatible OpenVINO devices were discovered[/dim]"
                )
            continue
        if command.startswith("/search"):
            query = command[len("/search"):].strip()
            if not query:
                console.print("[dim]Usage: /search <query>[/dim]")
                continue
            try:
                results = search_models(query, limit=10)
                console.print(
                    "[dim]"
                    + ("\n".join(results) if results else "No models found")
                    + "[/dim]"
                )
            except RuntimeError as error:
                console.print(f"[dim]{error}[/dim]")
            continue
        messages.append({"role": "user", "content": text})
        console.print("[bold magenta]Assistant[/bold magenta]")
        answer = engine.generate(messages, max_tokens, 0.7, 0.9)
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
    run.add_argument(
        "--backend",
        choices=("auto", "openvino", "iree"),
        default="auto",
    )
    run.add_argument("--max-tokens", type=int, default=512)
    run.add_argument("--revision")
    run.add_argument("--token")

    serve = sub.add_parser("serve", help="Start an OpenAI-compatible server")
    serve.add_argument("model", help="Hugging Face model ID or alias")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    serve.add_argument("--device", default="CPU")
    serve.add_argument(
        "--backend",
        choices=("auto", "openvino", "iree"),
        default="auto",
    )
    serve.add_argument("--max-tokens", type=int, default=512)
    serve.add_argument("--revision")
    serve.add_argument("--token")
    serve.add_argument(
        "--api-token",
        help="Require Bearer authentication on API endpoints",
    )
    serve.add_argument(
        "--request-timeout",
        type=float,
        help="Maximum seconds for one generation request",
    )
    serve.add_argument(
        "--concurrency-limit",
        type=int,
        help="Maximum concurrent API generation requests",
    )
    serve.add_argument(
        "--chat",
        action="store_true",
        help="Also open interactive terminal chat using the same model",
    )

    chat = sub.add_parser("chat", help="Alias for run")
    chat.add_argument("model")
    chat.add_argument("--device", default="CPU")
    chat.add_argument(
        "--backend",
        choices=("auto", "openvino", "iree"),
        default="auto",
    )
    chat.add_argument("--max-tokens", type=int, default=512)
    chat.add_argument("--revision")
    chat.add_argument("--token")

    search = sub.add_parser("search", help="Search Hugging Face text-generation models")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=20)
    search.add_argument("--openvino", action="store_true")
    search.add_argument("--token")

    sub.add_parser(
        "search-devices",
        help="Discover compatible devices in the local OpenVINO runtime",
    )
    sub.add_parser(
        "diagnose",
        help="Inspect local runtime, hardware, and engine compatibility",
    )
    sub.add_parser(
        "devices",
        help=argparse.SUPPRESS,
    )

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
    parser.add_argument(
        "--backend",
        choices=("auto", "openvino", "iree"),
        default="auto",
    )
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    subcommands = {
        "run",
        "serve",
        "chat",
        "search",
        "search-devices",
        "devices",
        "setup",
        "export",
        "diagnose",
    }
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
        if args.token:
            os.environ["HF_TOKEN"] = args.token
        try:
            run_chat(
                args.model,
                args.device,
                args.max_tokens,
                backend=args.backend,
                revision=args.revision,
                token=args.token,
            )
        except RuntimeError as error:
            terminal_console().print(f"[bold red]Error[/bold red]: {error}")
            raise SystemExit(1) from None
    elif args.command == "search":
        if args.token:
            os.environ["HF_TOKEN"] = args.token
        for model_id in search_models(
            args.query,
            limit=args.limit,
            openvino_only=args.openvino,
            token=args.token,
        ):
            console = terminal_console()
            console.print(model_id)
    elif args.command == "diagnose":
        from .diagnose import collect_diagnostics, format_diagnostics

        console = terminal_console()
        for line in format_diagnostics(collect_diagnostics()):
            console.print(line)
    elif args.command in {"search-devices", "devices"}:
        console = terminal_console()
        devices = discover_devices()
        if not devices:
            console.print(
                "[yellow]No compatible OpenVINO devices were discovered[/yellow]"
            )
            raise SystemExit(1)
        for device in devices:
            details = []
            if device.full_name:
                details.append(device.full_name)
            if device.optimization_capabilities:
                details.append(
                    "capabilities: " + ", ".join(device.optimization_capabilities)
                )
            suffix = f" ({'; '.join(details)})" if details else ""
            console.print(
                f"[green]{device.name}[/green]{suffix} "
                f"--device {device.name}"
            )
    elif args.command == "setup":
        run_setup()
    elif args.command == "serve":
        if args.token:
            os.environ["HF_TOKEN"] = args.token
        config = load_config()
        host = args.host or config.default_host
        port = args.port if args.port is not None else config.default_port
        api_token = (
            args.api_token
            or os.environ.get("OVUTILS_API_TOKEN")
            or config.api_token
        )
        request_timeout = (
            args.request_timeout
            if args.request_timeout is not None
            else config.request_timeout
        )
        concurrency_limit = (
            args.concurrency_limit
            if args.concurrency_limit is not None
            else config.concurrency_limit
        )
        if not host.strip():
            terminal_console().print(
                "[bold red]Server host cannot be empty[/bold red]"
            )
            raise SystemExit(1)
        if not math.isfinite(request_timeout) or request_timeout <= 0:
            terminal_console().print(
                "[bold red]Request timeout must be greater than zero[/bold red]"
            )
            raise SystemExit(1)
        if concurrency_limit <= 0:
            terminal_console().print(
                "[bold red]Concurrency limit must be at least one[/bold red]"
            )
            raise SystemExit(1)
        if not is_loopback_host(host) and not api_token:
            terminal_console().print(
                "[bold red]Refusing to expose the API without authentication[/bold red]: "
                "use --api-token or set OVUTILS_API_TOKEN when binding to a non-loopback host."
            )
            raise SystemExit(1)
        try:
            engine, model_name = load_engine(
                args.model,
                args.device,
                backend=args.backend,
                revision=args.revision,
                token=args.token,
            )
        except RuntimeError as error:
            terminal_console().print(f"[bold red]Error[/bold red]: {error}")
            raise SystemExit(1) from None
        app = create_app(
            engine,
            model_name,
            api_token=api_token,
            request_timeout=request_timeout,
            concurrency_limit=concurrency_limit,
        )
        if args.chat:
            server = uvicorn.Server(
                uvicorn.Config(
                    app,
                    host=host,
                    port=port,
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
                f"[green]API[/green]: http://{host}:{port}/v1"
            )
            run_chat(
                args.model,
                args.device,
                args.max_tokens,
                backend=args.backend,
                engine=engine,
                model_name=model_name,
                api_host=host,
                api_port=port,
                revision=args.revision,
                token=args.token,
            )
        else:
            uvicorn.run(
                app,
                host=host,
                port=port,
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
            try:
                run_chat(args.model_shorthand, args.device, args.max_tokens)
            except RuntimeError as error:
                terminal_console().print(f"[bold red]Error[/bold red]: {error}")
                raise SystemExit(1) from None
    else:
        parser.print_help()
