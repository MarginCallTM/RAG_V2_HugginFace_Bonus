"""Test incremental CLI routing and errors without loading MiniLM."""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from src.cli import CliError, RagCli
from src.generations import GenerationReference
from src.manifest import ManifestDiff


@pytest.mark.parametrize("existing", [False, True])
def test_incremental_cli_selects_initial_or_update_service(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], existing: bool,
) -> None:
    """Pass configurable paths and encoder settings to the correct service."""
    processed = tmp_path / "processed"
    raw = tmp_path / "raw"
    if existing:
        processed.mkdir()
        (processed / "current.json").write_text("{}", encoding="utf-8")
    reference = GenerationReference(generation_id="a" * 32)
    changes = ManifestDiff(
        unchanged=["keep.txt"], added=["new.txt"],
        modified=["edit.txt"], deleted=["old.txt"],
    )

    with (
        patch("src.embeddings.SemanticEncoder") as encoder_class,
        patch(
            "src.indexing_service.create_initial_generation",
            return_value=reference,
        ) as initial,
        patch(
            "src.indexing_service.update_active_generation",
            return_value=(reference, changes),
        ) as update,
    ):
        RagCli().index_incremental(
            raw_dir=str(raw), processed_dir=str(processed),
            max_chunk_size=500, batch_size=2, max_tokens=128,
        )

    encoder_class.assert_called_once()
    config = encoder_class.call_args.args[0]
    assert config.batch_size == 2
    assert config.max_tokens == 128
    selected = update if existing else initial
    other = initial if existing else update
    selected.assert_called_once_with(
        raw_dir=raw, project_root=Path.cwd(), processed_dir=processed,
        encoder=encoder_class.return_value, max_chunk_size=500,
    )
    other.assert_not_called()
    output = capsys.readouterr().out
    assert f"Active generation: {reference.generation_id}" in output
    if existing:
        assert "1 unchanged, 1 added, 1 modified, 1 deleted" in output
    else:
        assert "Building the first generation" in output


@pytest.mark.parametrize(
    "option,value",
    [
        ("max_chunk_size", "abc"), ("max_chunk_size", True),
        ("max_chunk_size", 0), ("max_chunk_size", 2001),
        ("batch_size", 1.5), ("batch_size", False), ("batch_size", 0),
        ("max_tokens", "256"), ("max_tokens", 2), ("max_tokens", 257),
        ("force_rebuild", "False"), ("force_rebuild", 1),
    ],
)
def test_incremental_cli_rejects_invalid_options_before_model_load(
    option: str, value: Any,
) -> None:
    """Reject invalid options without model loading or publication."""
    options = {option: value}
    with patch("src.embeddings.SemanticEncoder") as encoder_class:
        with pytest.raises(CliError, match=option):
            RagCli().index_incremental(**options)

    encoder_class.assert_not_called()


def test_incremental_cli_reports_corrupt_reference_without_rebuilding(
    tmp_path: Path,
) -> None:
    """Surface an invalid active pointer instead of replacing it."""
    target = tmp_path / "current.json"
    target.write_text("{", encoding="utf-8")
    with (
        patch("src.embeddings.SemanticEncoder"),
        patch("src.indexing_service.create_initial_generation") as initial,
    ):
        with pytest.raises(CliError, match="Incremental indexing failed"):
            RagCli().index_incremental(processed_dir=str(tmp_path))

    initial.assert_not_called()
    assert target.read_text(encoding="utf-8") == "{"


@pytest.mark.parametrize(
    "error", [OSError("Disk full"), RuntimeError("Encoding failed")],
)
def test_incremental_cli_wraps_service_errors(
    tmp_path: Path, error: Exception,
) -> None:
    """Report expected failures as CliError with the original cause."""
    with (
        patch("src.embeddings.SemanticEncoder"),
        patch(
            "src.indexing_service.create_initial_generation",
            side_effect=error,
        ),
    ):
        with pytest.raises(CliError, match=str(error)) as caught:
            RagCli().index_incremental(processed_dir=str(tmp_path))

    assert caught.value.__cause__ is error


@pytest.mark.parametrize("existing", [False, True])
def test_force_rebuild_cli_uses_full_builder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], existing: bool,
) -> None:
    """Force rebuilding with no reference or with a damaged reference."""
    if existing:
        (tmp_path / "current.json").write_text("{", encoding="utf-8")
    reference = GenerationReference(generation_id="b" * 32)
    with (
        patch("src.embeddings.SemanticEncoder") as encoder,
        patch("src.indexing_service.create_initial_generation") as initial,
        patch("src.indexing_service.update_active_generation") as update,
        patch(
            "src.indexing_service.rebuild_generation", return_value=reference,
        ) as rebuild,
    ):
        RagCli().index_incremental(
            raw_dir="raw", processed_dir=str(tmp_path),
            max_chunk_size=500, force_rebuild=True,
        )

    rebuild.assert_called_once_with(
        raw_dir=Path("raw"), project_root=Path.cwd(), processed_dir=tmp_path,
        encoder=encoder.return_value, max_chunk_size=500,
    )
    initial.assert_not_called()
    update.assert_not_called()
    assert "Forcing a full reconstruction" in capsys.readouterr().out
