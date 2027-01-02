from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from ovutils.engine import create_engine, validate_backend_dependencies
from ovutils.model import download_model, download_onnx_model, resolve_model_name

DEFAULT_PROMPTS = [
    "Reply with the word ready.",
    "What is 12 multiplied by 7?",
    "Write a Python function that returns the factorial of a number.",
    "Summarize in one sentence: water is essential for life.",
    "Name the capital of France.",
    "Explain why the sky appears blue.",
    "Write a short polite reply to a delayed meeting invitation.",
    "List three benefits of regular exercise.",
]


@dataclass(frozen=True)
class HarnessResult:
    name: str
    prompt: str
    status: str
    seconds: float
    tokens: int
    tokens_per_second: float
    answer: str
    error: str | None = None


def _flatten_messages(value: object) -> str:
    if not isinstance(value, list):
        return ""
    parts = []
    for item in value:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "user"))
        content = item.get("content", item.get("text", ""))
        if content:
            parts.append(f"{role}: {content}")
    return "\n".join(parts)


def extract_prompt(row: dict, prompt_field: str | None = None) -> str:
    fields = (
        [prompt_field]
        if prompt_field
        else ["prompt", "instruction", "question", "text", "messages", "conversations"]
    )
    for field in fields:
        if not field or field not in row:
            continue
        value = row[field]
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list):
            if field in {"messages", "conversations"}:
                flattened = _flatten_messages(value)
                if flattened:
                    return flattened
            for item in value:
                if isinstance(item, str) and item.strip():
                    return item.strip()
    return ""


def load_prompts(
    dataset: str | None,
    limit: int,
    split: str,
    prompt_field: str | None,
) -> list[str]:
    if limit < 1:
        raise RuntimeError("--limit must be at least 1")
    if not dataset:
        return DEFAULT_PROMPTS[:limit]

    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "The optional datasets package is required. "
            "Install it with: uv pip install --python <python> datasets"
        ) from error

    loaded = load_dataset(dataset, split=f"{split}[:{limit}]")
    prompts = [
        prompt
        for row in loaded
        if (prompt := extract_prompt(dict(row), prompt_field))
    ]
    if not prompts:
        raise RuntimeError(
            f"No prompts found in dataset '{dataset}'. "
            "Use --prompt-field to select a prompt column."
        )
    return prompts


def validate_answer(answer: str) -> tuple[bool, str | None]:
    stripped = answer.strip()
    if not stripped:
        return False, "empty answer"
    if len(stripped) < 2:
        return False, "answer too short"
    compact = "".join(stripped.split())
    if compact and len(set(compact)) == 1:
        return False, "answer repeats one character"
    if compact and len(compact) >= 4:
        unique_ratio = len(set(compact)) / len(compact)
        if unique_ratio < 0.2:
            return False, "answer is repetitive"
    if stripped in {"<|im_end|>", "<|endoftext|>", "assistant:", "Assistant:"}:
        return False, "only a control marker was generated"
    return True, None


def run_harness(
    model_id: str,
    prompts: Iterable[str],
    *,
    device: str = "CPU",
    backend: str = "iree",
    max_tokens: int = 32,
    warmup: bool = True,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> list[HarnessResult]:
    if max_tokens < 1:
        raise RuntimeError("--max-tokens must be at least 1")
    if temperature < 0 or temperature > 2:
        raise RuntimeError("temperature must be between 0 and 2")
    if top_p < 0 or top_p > 1:
        raise RuntimeError("top_p must be between 0 and 1")
    validate_backend_dependencies(backend)
    resolved_model = resolve_model_name(model_id)
    if backend.lower() == "iree":
        model_path = download_onnx_model(resolved_model)
    else:
        model_path = download_model(resolved_model)
    setup_started = time.perf_counter()
    engine = create_engine(model_path, device, backend=backend)
    print(
        f"SETUP backend={backend} device={device} "
        f"onnx={getattr(engine, 'onnx_path', model_path)} "
        f"seconds={time.perf_counter() - setup_started:.2f}"
    )

    if warmup:
        started = time.perf_counter()
        for _ in engine.stream(
            [{"role": "user", "content": "Reply with ready."}],
            max_new_tokens=4,
            temperature=temperature,
            top_p=top_p,
        ):
            pass
        print(f"WARMUP  ready={time.perf_counter() - started:.2f}s")

    results = []
    for index, prompt in enumerate(prompts, start=1):
        started = time.perf_counter()
        answer = ""
        error = None
        status = "FAILED"
        try:
            pieces = []
            last_heartbeat = started
            for piece in engine.stream(
                [{"role": "user", "content": prompt}],
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            ):
                pieces.append(piece)
                now = time.perf_counter()
                if now - last_heartbeat >= 10:
                    print(
                        f"[RUNNING] prompt-{index}: "
                        f"{now - started:.2f}s "
                        f"{len(pieces)} chunks"
                    )
                    last_heartbeat = now
            answer = "".join(pieces)
            valid, error = validate_answer(answer)
            status = "WORKED" if valid else "FAILED"
        except (OSError, RuntimeError, TypeError, ValueError) as caught:
            error = f"{type(caught).__name__}: {caught}"
        elapsed = time.perf_counter() - started
        encode = getattr(engine, "_encode", None)
        if answer and callable(encode):
            try:
                tokens = len(encode(answer))
            except (OSError, RuntimeError, TypeError, ValueError):
                tokens = len(answer.split())
        else:
            tokens = len(answer.split()) if answer else 0
        tokens_per_second = tokens / elapsed if elapsed > 0 else 0.0
        result = HarnessResult(
            name=f"prompt-{index}",
            prompt=prompt,
            status=status,
            seconds=elapsed,
            tokens=tokens,
            tokens_per_second=tokens_per_second,
            answer=answer.strip(),
            error=error,
        )
        results.append(result)
        detail = f"{elapsed:.2f}s {tokens}tok {tokens_per_second:.2f}tok/s"
        if backend.lower() == "iree" and tokens_per_second < 1.0:
            detail += " BELOW_USABLE_THRESHOLD"
        if error:
            detail += f" {error}"
        print(f"[{status}] prompt-{index}: {detail}")

    worked = sum(result.status == "WORKED" for result in results)
    print(
        f"SUMMARY worked={worked}/{len(results)} "
        f"failed={len(results) - worked}"
    )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run deterministic IREE chat prompts without Gradio",
    )
    parser.add_argument(
        "--model",
        default="onnx-community/Qwen2.5-0.5B-Instruct",
    )
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--backend", default="iree")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--dataset")
    parser.add_argument("--split", default="train")
    parser.add_argument("--prompt-field")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--results")
    args = parser.parse_args(argv)

    prompts = load_prompts(
        args.dataset,
        args.limit,
        args.split,
        args.prompt_field,
    )
    results = run_harness(
        args.model,
        prompts,
        device=args.device,
        backend=args.backend,
        max_tokens=args.max_tokens,
        warmup=not args.no_warmup,
    )
    if args.results:
        Path(args.results).write_text(
            json.dumps([asdict(result) for result in results], indent=2),
            encoding="utf-8",
        )
        print(f"RESULTS {args.results}")
    return 0 if all(result.status == "WORKED" for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
