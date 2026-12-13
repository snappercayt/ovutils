from ovutils.iree_chat_harness import extract_prompt, validate_answer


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
