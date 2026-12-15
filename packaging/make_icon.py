"""Gera packaging/icone.ico a partir do SVG de origem (src/separador/gui/icons/app.svg).

Cada tamanho (16 a 256 px) é desenhado direto do SVG pelo Qt, sem reamostrar um bitmap
maior, e gravado como PNG dentro do .ico (formato aceito pelo Windows desde o Vista).
Rode depois de mudar o SVG: uv run python packaging/make_icon.py
"""

import struct
import sys
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "src" / "separador" / "gui" / "icons" / "app.svg"
TARGET = ROOT / "packaging" / "icone.ico"
SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
ICO_HEADER = struct.Struct("<HHH")  # reservado, tipo (1 = ícone), quantidade de imagens
ICO_ENTRY = struct.Struct("<BBBBHHII")  # largura, altura, cores, reservado, planos, bits,
# tamanho dos dados, posição dos dados


def render_png(renderer: QSvgRenderer, size: int) -> bytes:
    """Desenha o SVG em `size` x `size` px com fundo transparente e devolve o PNG."""
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter)
    painter.end()
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not image.save(buffer, "PNG"):
        raise RuntimeError(f"Não foi possível gerar o PNG de {size} px.")
    return bytes(data.data())


def build_ico(images: dict[int, bytes]) -> bytes:
    """Monta o .ico com uma entrada PNG por tamanho (256 é gravado como 0 no cabeçalho)."""
    header = ICO_HEADER.pack(0, 1, len(images))
    offset = ICO_HEADER.size + ICO_ENTRY.size * len(images)
    entries = b""
    for size, png in images.items():
        side = 0 if size >= 256 else size
        entries += ICO_ENTRY.pack(side, side, 0, 0, 1, 32, len(png), offset)
        offset += len(png)
    return header + entries + b"".join(images.values())


def main() -> int:
    app = QGuiApplication(sys.argv[:1])  # o QPainter precisa de uma aplicação Qt
    renderer = QSvgRenderer(str(SOURCE))
    if not renderer.isValid():
        print(f"SVG inválido: {SOURCE}", file=sys.stderr)
        return 1
    TARGET.write_bytes(build_ico({size: render_png(renderer, size) for size in SIZES}))
    print(f"{TARGET} gerado com {len(SIZES)} tamanhos ({SIZES[0]} a {SIZES[-1]} px).")
    del app
    return 0


if __name__ == "__main__":
    sys.exit(main())
