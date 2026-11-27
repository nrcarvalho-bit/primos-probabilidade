"""Manifesto de execução: registra o que é preciso para reproduzir e auditar uma execução."""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

MANIFEST_VERSION = 1
_LIBRARIES = ("numpy", "scipy", "matplotlib", "PyYAML")
_HASH_BLOCK = 1 << 20


def file_sha256(path: Path | str) -> str:
    """SHA-256 (hexadecimal) do conteúdo de um arquivo.

    Pré-condições: ``path`` aponta para um arquivo existente e legível.
    Pós-condições: string de 64 caracteres hexadecimais; depende só dos bytes do arquivo.
    Invariantes: o arquivo não é alterado.
    Erros: FileNotFoundError se o arquivo não existir.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(_HASH_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(root: Path, *args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def git_state(root: Path | str) -> dict[str, Any]:
    """Commit atual e se há alterações em arquivos rastreados (``dirty``).

    Pós-condições: ``{"commit": str | None, "dirty": bool | None}``; ambos ``None`` se ``root``
    não for um repositório Git ou o Git não estiver disponível. Arquivos não rastreados (por
    exemplo, as próprias saídas da execução) não contam como alteração.
    Invariantes: somente leitura; não altera o repositório.
    """
    commit = _git(Path(root), "rev-parse", "HEAD")
    if not commit:
        return {"commit": None, "dirty": None}
    status = _git(Path(root), "status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def build_manifest(
    *,
    config_path: Path | str,
    config_values: dict[str, Any],
    results: dict[str, Any],
    outputs: Sequence[Path | str],
    root: Path | str,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Monta o manifesto de uma execução (dicionário serializável em YAML).

    Pré-condições:
        config_path e todos os ``outputs`` existem. ``config_values`` e ``results`` contêm só
        tipos simples (int, float, str, bool, None, listas e dicionários desses tipos).
        ``now``, se dado, tem fuso horário.

    Pós-condições:
        Dicionário com versão do manifesto, data (UTC), projeto, Git, ambiente, configuração
        (com hash), resultados e saídas (caminho relativo a ``root``, hash e tamanho em bytes).

    Invariantes:
        Os arquivos não são alterados. A mesma entrada (e o mesmo ``now``) gera o mesmo manifesto.

    Erros:
        FileNotFoundError: configuração ou saída inexistente.
        ValueError: ``now`` sem fuso horário.
    """
    root_path = Path(root)
    config_file = Path(config_path)
    moment = now if now is not None else datetime.now(timezone.utc)
    if moment.tzinfo is None:
        raise ValueError("now deve ter fuso horário (use UTC)")
    return {
        "manifest_version": MANIFEST_VERSION,
        "generated_at_utc": moment.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "project": {"name": "primos-probabilidade", "version": _version("primos-probabilidade")},
        "git": git_state(root_path),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "libraries": {name: _version(name) for name in _LIBRARIES},
        },
        "config": {
            "file": _relative(config_file, root_path),
            "sha256": file_sha256(config_file),
            "values": config_values,
        },
        "results": results,
        "outputs": [
            {
                "path": _relative(Path(p), root_path),
                "sha256": file_sha256(p),
                "bytes": Path(p).stat().st_size,
            }
            for p in outputs
        ],
    }


def write_manifest(manifest: dict[str, Any], path: Path | str) -> Path:
    """Grava o manifesto em YAML (UTF-8), criando as pastas necessárias.

    Pré-condições: ``manifest`` só com tipos simples; valores NumPy são recusados.
    Pós-condições: arquivo YAML legível por ``yaml.safe_load`` que reproduz ``manifest``.
    Erros: yaml.representer.RepresenterError se houver tipos não simples (nada é gravado).
    """
    text = yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target
