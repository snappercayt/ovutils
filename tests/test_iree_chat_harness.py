import pytest

from ovutils.iree_chat_harness import (
    extract_prompt,
    load_prompts,
    run_harness,
    validate_answer,
)


def test_extract_prompt_prefers_named_prompt_field() -> None:
    row = {
        "instruction": "Ignore this",
        "prompt": "Use this prompt",
    }

    assert extract_prompt(row) == "Use this prompt"


def test_extract_prompt_supports_messages() -> None:
    row = {
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
    }

    assert extract_prompt(row) == "user: Hello\nassistant: Hi"


def test_validate_answer_rejects_empty_and_control_answers() -> None:
    assert validate_answer("") == (False, "empty answer")
    assert validate_answer("<|im_end|>") == (
        False,
        "only a control marker was generated",
    )
    assert validate_answer("The capital of France is Paris.") == (True, None)


@pytest.mark.parametrize(
    "answer",
    [
        ",,,,,,,,,,,,,,,,,,,,,",
        "!!!!!!!!",
        "aaaaaa",
    ],
)
def test_validate_answer_rejects_repetitive_answers(answer: str) -> None:
    valid, error = validate_answer(answer)
    assert valid is False
    assert error in {"answer repeats one character", "answer is repetitive"}


@pytest.mark.parametrize("limit", [0, -1])
def test_load_prompts_rejects_non_positive_limit(limit: int) -> None:
    with pytest.raises(RuntimeError, match="--limit must be at least 1"):
        load_prompts(None, limit, "train", None)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_tokens": 0}, "--max-tokens must be at least 1"),
        ({"temperature": -0.1}, "temperature must be between 0 and 2"),
        ({"temperature": 2.1}, "temperature must be between 0 and 2"),
        ({"top_p": -0.1}, "top_p must be between 0 and 1"),
        ({"top_p": 1.1}, "top_p must be between 0 and 1"),
    ],
)
def test_run_harness_rejects_invalid_sampling_parameters(
    kwargs: dict,
    message: str,
) -> None:
    with pytest.raises(RuntimeError, match=message):
        run_harness("test/model", ["Hello"], **kwargs)
