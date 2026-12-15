"""Apoio à publicação de versões (.github/workflows/release.yml).

python packaging/publicacao.py conferir-tag <tag>
    Falha se a tag (por exemplo v2.0.1) não corresponde ao APP_VERSION do config.py.

python packaging/publicacao.py notas <tag> <pasta do instalador> <pasta de saída>
    Grava notas.md (texto da Release, em português, com os commits desde a tag anterior) e
    SHA256SUMS.txt na pasta de saída, e mostra no console os arquivos a publicar.
"""

import hashlib
import re
import subprocess
import sys
from pathlib import Path

from separador import config

ROOT = Path(__file__).resolve().parent.parent
NOTES_FILENAME = "notas.md"
CHECKSUMS_FILENAME = "SHA256SUMS.txt"


def tag_problem(tag: str) -> str | None:
    """Mensagem de erro se a tag não é a da versão atual; None se está certa."""
    expected = f"v{config.APP_VERSION}"
    if tag == expected:
        return None
    return (
        f"A tag {tag} não corresponde ao APP_VERSION {config.APP_VERSION} do config.py "
        f"(esperado: {expected})."
    )


def git(*args: str) -> str | None:
    """Saída do git no repositório, ou None se o comando falhar."""
    result = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, encoding="utf-8", check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def previous_tag(tag: str) -> str | None:
    """Tag de versão anterior no histórico, ou None se esta é a primeira."""
    return git("describe", "--tags", "--abbrev=0", "--match", "v*", f"{tag}^")


def changes_since(previous: str | None, tag: str) -> list[str]:
    """Assuntos dos commits entre as duas tags, do mais antigo ao mais novo."""
    revisions = tag if previous is None else f"{previous}..{tag}"
    subjects = git("log", "--reverse", "--no-merges", "--format=%s", revisions)
    if subjects is None:
        raise RuntimeError(f"Não foi possível ler os commits de {revisions}.")
    return subjects.splitlines()


def installer_files(folder: Path, version: str) -> list[Path]:
    """O instalador da versão e as partes .bin, em ordem. Falha se faltar alguma."""
    installers = list(folder.glob(f"*-{version}-instalador.exe"))
    if len(installers) != 1:
        raise RuntimeError(f"Esperado um instalador {version} em {folder}: {installers}.")
    installer = installers[0]
    parts: dict[int, Path] = {}
    for path in folder.glob(f"{installer.stem}-*.bin"):
        if match := re.fullmatch(r".*-(\d+)", path.stem):
            parts[int(match.group(1))] = path
    if not parts or sorted(parts) != list(range(1, len(parts) + 1)):
        raise RuntimeError(f"Partes .bin do instalador incompletas: {sorted(parts)}.")
    return [installer, *(parts[number] for number in sorted(parts))]


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def format_size(size: int) -> str:
    """Tamanho como o Explorador de Arquivos mostra, com vírgula decimal."""
    if size >= 1024**3:
        return f"{size / 1024**3:.2f} GB".replace(".", ",")
    return f"{size / 1024**2:.1f} MB".replace(".", ",")


def release_notes(
    tag: str, previous: str | None, changes: list[str], files: list[tuple[str, int, str]]
) -> str:
    """Texto da Release; `files` traz nome, tamanho em bytes e SHA-256."""
    installer = files[0][0]
    if previous is None:
        compare = []
    else:
        url = f"{config.REPOSITORY_URL}/compare/{previous}...{tag}"
        compare = ["", f"Comparação completa: [{previous}...{tag}]({url})"]
    lines = [
        f"{config.APP_DESCRIPTION}.",
        "",
        "## Como instalar",
        "",
        f"1. Baixe **todos** os arquivos do instalador ({len(files)}: o `.exe` e os `.bin`) "
        "para a **mesma pasta**, sem mudar os nomes.",
        f"2. Abra `{installer}`.",
        "3. O instalador não tem assinatura digital: se o Windows mostrar "
        '"O Windows protegeu o computador", clique em **Mais informações** e em '
        "**Executar assim mesmo**.",
        "",
        "Windows 10 ou 11 de 64 bits. Uma GPU NVIDIA é opcional, mas deixa tudo bem mais "
        "rápido. Os modelos de IA são baixados no primeiro uso.",
        "",
        "## Mudanças" if previous is None else f"## Mudanças desde a {previous}",
        "",
        *(f"- {change}" for change in changes),
        *compare,
        "",
        "## Arquivos e SHA-256",
        "",
        "| Arquivo | Tamanho | SHA-256 |",
        "|---|---|---|",
        *(f"| {name} | {format_size(size)} | `{digest}` |" for name, size, digest in files),
        "",
        "Para conferir no PowerShell: `Get-FileHash <arquivo>`. As mesmas somas estão em "
        f"`{CHECKSUMS_FILENAME}`.",
        "",
        f"Código-fonte desta versão: [{tag}]({config.REPOSITORY_URL}/tree/{tag}) "
        f"({config.APP_LICENSE}).",
    ]
    return "\n".join(lines) + "\n"


def write_notes(tag: str, installer_dir: Path, output_dir: Path) -> None:
    previous = previous_tag(tag)
    paths = installer_files(installer_dir, config.APP_VERSION)
    files = [(path.name, path.stat().st_size, sha256(path)) for path in paths]
    notes = release_notes(tag, previous, changes_since(previous, tag), files)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / NOTES_FILENAME).write_text(notes, encoding="utf-8", newline="\n")
    checksums = "".join(f"{digest}  {name}\n" for name, _, digest in files)
    (output_dir / CHECKSUMS_FILENAME).write_text(checksums, encoding="utf-8", newline="\n")
    for name, size, digest in files:
        print(f"{digest}  {format_size(size):>10}  {name}")


def main(args: list[str]) -> int:
    if len(args) == 2 and args[0] == "conferir-tag":
        problem = tag_problem(args[1])
        print(problem or f"A tag {args[1]} corresponde ao APP_VERSION.")
        return 1 if problem else 0
    if len(args) == 4 and args[0] == "notas":
        write_notes(args[1], Path(args[2]), Path(args[3]))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
