"""Licença do app e licenças de terceiros do app empacotado.

uv run python packaging/licencas.py verificar
    Confere se o packaging/LICENCAS-TERCEIROS.txt cita todas as distribuições Python
    que o app usa em tempo de execução (dependências do pacote separador, sem as de
    desenvolvimento e de build). Falha listando as que faltam.

uv run python packaging/licencas.py copiar <pasta do app>
    Copia para a raiz da pasta do app a licença do próprio app (LICENSE do repositório,
    GPL-3.0, como LICENSE.txt) e o LICENCAS-TERCEIROS.txt; e para <pasta do app>/licencas
    os textos de licença de cada distribuição (como vêm nos pacotes instalados), o da
    LGPL versão 3 (packaging/licencas) e a licença do Python.
"""

import re
import shutil
import sys
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from separador import config

PACKAGING = Path(__file__).resolve().parent
NOTICE = PACKAGING / config.THIRD_PARTY_NOTICES_FILENAME
APP_LICENSE = PACKAGING.parent / "LICENSE"
LICENSE_TEXTS = PACKAGING / "licencas"
ROOT_DISTRIBUTION = "separador"
LICENSE_FILE = re.compile(r"(licen[cs]e|copying|notice|authors)", re.IGNORECASE)


def runtime_distributions() -> dict[str, metadata.Distribution]:
    """Distribuições exigidas (direta ou indiretamente) pelo pacote, sem os extras."""
    found: dict[str, metadata.Distribution] = {}
    pending = [ROOT_DISTRIBUTION]
    while pending:
        name = canonicalize_name(pending.pop())
        if name in found:
            continue
        distribution = metadata.distribution(name)
        found[name] = distribution
        for raw in distribution.requires or []:
            requirement = Requirement(raw)
            if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
                pending.append(requirement.name)
    del found[canonicalize_name(ROOT_DISTRIBUTION)]
    return found


def missing_from_notice(names: list[str], notice: str) -> list[str]:
    """Distribuições que o aviso não cita (comparação sem diferenciar - _ . e maiúsculas)."""
    cited = {canonicalize_name(word) for word in re.findall(r"[A-Za-z0-9][\w.-]*", notice)}
    return [name for name in names if name not in cited]


def verify() -> int:
    names = sorted(runtime_distributions())
    missing = missing_from_notice(names, NOTICE.read_text(encoding="utf-8"))
    if missing:
        print(f"{NOTICE.name} não cita: {', '.join(missing)}", file=sys.stderr)
        return 1
    print(f"{NOTICE.name} cita as {len(names)} distribuições usadas pelo app.")
    return 0


def license_files(distribution: metadata.Distribution) -> list[Path]:
    """Arquivos de licença declarados pela distribuição (pasta licenses/ e similares)."""
    files: list[Path] = []
    for entry in distribution.files or []:
        if LICENSE_FILE.search(entry.name) and not entry.name.endswith((".py", ".pyc")):
            path = Path(str(distribution.locate_file(entry)))
            if path.is_file():
                files.append(path)
    return files


def copy_texts(app_dir: Path) -> int:
    target = app_dir / "licencas"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    copied = 0
    for name, distribution in sorted(runtime_distributions().items()):
        folder = target / f"{name}-{distribution.version}"
        for path in license_files(distribution):
            destination = folder / path.name
            if destination.exists():  # nomes repetidos em subpastas (ex.: third_party/)
                destination = folder / f"{path.parent.name}-{path.name}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
            copied += 1
    for path in sorted(LICENSE_TEXTS.glob("*.txt")):
        shutil.copyfile(path, target / path.name)
        copied += 1
    shutil.copyfile(Path(sys.base_prefix) / "LICENSE.txt", target / "Python-LICENSE.txt")
    shutil.copyfile(NOTICE, app_dir / NOTICE.name)
    shutil.copyfile(APP_LICENSE, app_dir / config.APP_LICENSE_FILENAME)
    print(f"{copied + 3} arquivo(s) de licença copiados para {target}.")
    return 0


def main(args: list[str]) -> int:
    if args == ["verificar"]:
        return verify()
    if len(args) == 2 and args[0] == "copiar":
        return copy_texts(Path(args[1]))
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
