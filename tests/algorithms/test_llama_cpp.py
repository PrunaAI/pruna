from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pruna.algorithms.llama_cpp import LlamaCpp


class _DummyArtifact:
    """Minimal stand-in implementing ``save_pretrained`` for unit tests."""

    def __init__(self, name_or_path: str | None = None) -> None:
        if name_or_path is not None:
            self.config = SimpleNamespace(_name_or_path=name_or_path)

    def save_pretrained(self, save_directory: str | Path) -> None:
        Path(save_directory).mkdir(parents=True, exist_ok=True)


def _setup_converter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[LlamaCpp, list[list[str]]]:
    """Patch script lookup and ``subprocess.run`` on a ``LlamaCpp`` instance."""
    algo = LlamaCpp()
    fake_script = tmp_path / "convert_hf_to_gguf.py"
    fake_script.write_text("# stub\n", encoding="utf-8")
    monkeypatch.setattr(algo, "_get_conversion_script", lambda: fake_script)

    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return algo, recorded_cmds


@pytest.mark.cpu
def test_convert_to_gguf_passes_stable_model_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify two conversions from different temp dirs pass the same stable ``--model-name``."""
    algo, cmds = _setup_converter(monkeypatch, tmp_path)
    model = _DummyArtifact("Qwen/Qwen2.5-Coder-1.5B-Instruct")
    smash_config: Any = SimpleNamespace(tokenizer=_DummyArtifact())

    run1_dir = tmp_path / "run1"
    run2_dir = tmp_path / "run2"
    run1_dir.mkdir()
    run2_dir.mkdir()

    algo._convert_to_gguf(model, tmp_path / "out1.gguf", run1_dir, smash_config)
    algo._convert_to_gguf(model, tmp_path / "out2.gguf", run2_dir, smash_config)

    assert len(cmds) == 2
    assert cmds[0][2] != cmds[1][2]
    for cmd in cmds:
        idx = cmd.index("--model-name")
        assert cmd[idx + 1] == "Qwen2.5-Coder-1.5B-Instruct"


@pytest.mark.cpu
@pytest.mark.parametrize("name_or_path", [None, "", ".", ".."])
def test_convert_to_gguf_falls_back_to_default_model_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name_or_path: str | None
) -> None:
    """Verify missing or empty ``_name_or_path`` falls back to ``"model"``."""
    algo, cmds = _setup_converter(monkeypatch, tmp_path)
    model = _DummyArtifact(name_or_path)
    smash_config: Any = SimpleNamespace(tokenizer=_DummyArtifact(), cache_dir=str(tmp_path / "cache"))

    _, f16_path, quant_path = algo._get_cache_paths(model, smash_config, "q4_k_m")
    assert f16_path.name == "model-f16.gguf"
    assert quant_path.name == "model-q4_k_m.gguf"

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    algo._convert_to_gguf(model, tmp_path / "out.gguf", run_dir, smash_config)

    assert len(cmds) == 1
    idx = cmds[0].index("--model-name")
    assert cmds[0][idx + 1] == "model"


@pytest.mark.cpu
@pytest.mark.parametrize("bad_name", ["-flag", "bad;cmd", "bad\nname"])
def test_convert_to_gguf_rejects_unsafe_model_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_name: str
) -> None:
    """Verify leading dashes and unsafe characters in model names are rejected."""
    algo, cmds = _setup_converter(monkeypatch, tmp_path)
    model = _DummyArtifact(bad_name)
    smash_config: Any = SimpleNamespace(tokenizer=_DummyArtifact())

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(ValueError, match="Unsafe model name"):
        algo._convert_to_gguf(model, tmp_path / "out.gguf", run_dir, smash_config)

    assert cmds == []


@pytest.mark.cpu
def test_gguf_metadata_load_uses_passed_model_name(tmp_path: Path) -> None:
    """Verify ``gguf.Metadata.load`` stores the passed model name instead of the temp dir name."""
    gguf = pytest.importorskip("gguf")
    dir_a = tmp_path / "tmp_abc123"
    dir_b = tmp_path / "tmp_xyz789"
    dir_a.mkdir()
    dir_b.mkdir()

    meta_a = gguf.Metadata.load(None, dir_a, model_name="Qwen2.5-Coder-1.5B-Instruct")
    meta_b = gguf.Metadata.load(None, dir_b, model_name="Qwen2.5-Coder-1.5B-Instruct")
    assert meta_a.name == "Qwen2.5-Coder-1.5B-Instruct"
    assert meta_b.name == "Qwen2.5-Coder-1.5B-Instruct"
