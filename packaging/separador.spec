# Empacotamento com o PyInstaller (rodado pelo packaging/build.ps1).
#
# Modo pasta (não onefile): dois executáveis compartilham a mesma pasta de bibliotecas
# (_internal). Interface gráfica: "<APP_NAME>.exe", sem console; linha de comando:
# "separador.exe", com console. O UPX fica desligado porque corrompe DLLs do CUDA.
#
# Tudo o que é carregado de forma dinâmica (e que a análise de imports não enxerga)
# é listado aqui; os hooks do PyInstaller e do pyinstaller-hooks-contrib cuidam do
# torch, Qt (plugins e traduções), soundfile, onnxruntime, av e rich.

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs
from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo,
    StringFileInfo,
    StringStruct,
    StringTable,
    VarFileInfo,
    VarStruct,
    VSVersionInfo,
)

from separador import config

PACKAGING = Path(SPECPATH)  # noqa: F821 - definido pelo PyInstaller
ICON = str(PACKAGING / "icone.ico")

DATAS = [
    *collect_data_files("separador"),  # style.qss e icons/ da interface
    *collect_data_files("faster_whisper"),  # assets/silero_vad_v6.onnx (filtro de voz)
    *collect_data_files("budoux"),  # models/*.json (expressões em japonês e chinês)
    *collect_data_files("demucs"),  # remote/*.yaml e files.txt (catálogo de modelos)
]
BINARIES = [
    # ctranslate2.dll, libiomp5md.dll e cudnn64_9.dll (carregada só na GPU).
    *collect_dynamic_libs("ctranslate2"),
]
HIDDEN_IMPORTS = [
    # Ativa o hook do pyinstaller-hooks-contrib que copia as DLLs do cuBLAS 12 para
    # nvidia/cublas/bin; o cuda_libs.py as pré-carrega antes do CTranslate2 na GPU.
    "nvidia.cublas",
    # Classes dos modelos que o demucs.hf importa pelo nome gravado nos pesos.
    "demucs.htdemucs",
    "demucs.hdemucs",
    "demucs.demucs",
]
EXCLUDES = [
    "tkinter",
    "_tkinter",
    "matplotlib",
    "IPython",
    "jupyter_client",
    "notebook",
    "pytest",
    "_pytest",
    "pytestqt",
    "hypothesis",
    "mypy",
    "PyInstaller",
    # torch.testing._internal fica: o torch.utils.checkpoint o importa ao carregar.
    "torch.utils.tensorboard",
    "tensorboard",
]


# Origens aceitas para DLLs e extensões: o ambiente do projeto, o Python base e o runtime do
# Visual C++ do Windows. Uma DLL de outro lugar (achada pelo PATH, por exemplo o OpenSSL do
# Git) pode ter o mesmo nome e uma versão incompatível e quebrar o app (ex.: o _ssl do Python).
ALLOWED_BINARY_ROOTS = [
    os.path.normcase(os.path.abspath(root)) + os.sep
    for root in (sys.prefix, sys.base_prefix, os.path.join(os.environ["SystemRoot"], "System32"))
]


def check_binary_sources(found: Analysis) -> None:  # noqa: F821
    """Interrompe o build se algum binário vier de fora das origens aceitas."""
    foreign = sorted(
        {
            source
            for _, source, _ in found.binaries
            if not os.path.normcase(os.path.abspath(source)).startswith(tuple(ALLOWED_BINARY_ROOTS))
        }
    )
    if foreign:
        raise SystemExit(
            "Binários de fora do ambiente (confira o PATH do build):\n  " + "\n  ".join(foreign)
        )


def version_numbers(version: str) -> tuple[int, int, int, int]:
    """"1.2.3" → (1, 2, 3, 0), o formato numérico das informações de versão do Windows."""
    parts = [int(part) for part in version.split(".")]
    if not 1 <= len(parts) <= 4:
        raise ValueError(f"Versão inválida para o Windows: {version!r}")
    padded = (parts + [0, 0, 0])[:4]
    return padded[0], padded[1], padded[2], padded[3]


def version_info(filename: str, description: str) -> VSVersionInfo:
    """Versão, produto e descrição (de config.py) gravados no executável."""
    numbers = version_numbers(config.APP_VERSION)
    strings = [
        StringStruct("FileDescription", description),
        StringStruct("FileVersion", config.APP_VERSION),
        StringStruct("InternalName", Path(filename).stem),
        StringStruct("OriginalFilename", filename),
        StringStruct("ProductName", config.APP_NAME),
        StringStruct("ProductVersion", config.APP_VERSION),
        StringStruct("Comments", config.APP_DESCRIPTION),
    ]
    return VSVersionInfo(
        ffi=FixedFileInfo(
            filevers=numbers,
            prodvers=numbers,
            mask=0x3F,
            flags=0x0,
            OS=0x40004,  # Windows NT, 32/64 bits
            fileType=0x1,  # aplicativo
            subtype=0x0,
            date=(0, 0),
        ),
        kids=[
            StringFileInfo([StringTable("041604B0", strings)]),  # português (Brasil), Unicode
            VarFileInfo([VarStruct("Translation", [0x0416, 1200])]),
        ],
    )


def analysis(script: str) -> Analysis:  # noqa: F821 - classes definidas pelo PyInstaller
    found = Analysis(  # noqa: F821
        [str(PACKAGING / script)],
        pathex=[],
        binaries=BINARIES,
        datas=DATAS,
        hiddenimports=HIDDEN_IMPORTS,
        excludes=EXCLUDES,
        noarchive=False,
    )
    check_binary_sources(found)
    return found


def executable(found: Analysis, name: str, console: bool, description: str) -> EXE:  # noqa: F821
    return EXE(  # noqa: F821
        PYZ(found.pure),  # noqa: F821
        found.scripts,
        [],
        exclude_binaries=True,
        name=name,
        console=console,
        icon=ICON,
        version=version_info(f"{name}.exe", description),
        upx=False,
    )


gui = analysis("entry_gui.py")
cli = analysis("entry_cli.py")

COLLECT(  # noqa: F821
    executable(gui, config.APP_NAME, console=False, description=config.APP_NAME),
    gui.binaries,
    gui.datas,
    executable(
        cli,
        config.CLI_EXECUTABLE_NAME,
        console=True,
        description=f"{config.APP_NAME} (linha de comando)",
    ),
    cli.binaries,
    cli.datas,
    name=config.APP_NAME,
    upx=False,
)
