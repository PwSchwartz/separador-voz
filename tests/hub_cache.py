"""Cache falso do Hugging Face Hub, com a mesma estrutura de pastas do real (sem rede)."""

from pathlib import Path

import pytest

from separador import config
from separador.engines.model_cache import huggingface_cache_dir

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def use_temporary_models_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Aponta MODELS_DIR para uma pasta vazia; devolve a pasta do cache do Hub."""
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    return huggingface_cache_dir()


def add_to_hub_cache(repo_id: str, files: dict[str, str]) -> Path:
    """Grava `files` como já baixados do repositório; devolve a pasta do snapshot."""
    repo_dir = huggingface_cache_dir() / ("models--" + repo_id.replace("/", "--"))
    refs = repo_dir / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(COMMIT, encoding="ascii")
    snapshot = repo_dir / "snapshots" / COMMIT
    for name, content in files.items():
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    snapshot.mkdir(parents=True, exist_ok=True)
    return snapshot
