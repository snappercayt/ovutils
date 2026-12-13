from ovutils.exporter import export_model


def test_export_extra_args_must_be_key_value(tmp_path) -> None:
    import pytest

    with pytest.raises(ValueError, match="KEY=VALUE"):
        export_model(
            "org/model",
            tmp_path,
            extra_args=["invalid"],
        )
