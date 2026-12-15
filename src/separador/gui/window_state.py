"""Tamanho e posição da janela, no texto guardado em UserPreferences.window_geometry.

O formato é "x,y,largura,altura,maximizada" (por exemplo "120,80,1120,860,0"). O
binário do QWidget.saveGeometry não serve: ao restaurar uma posição fora das telas,
o Qt encosta a janela num canto, e aqui ela deve ser centralizada na tela principal.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from PySide6.QtCore import QPoint, QRect, QSize

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class WindowGeometry:
    """Área da janela (sem a moldura) e se ela estava maximizada."""

    rect: QRect
    maximized: bool = False


def encode_geometry(geometry: WindowGeometry) -> str:
    rect = geometry.rect
    values = (rect.x(), rect.y(), rect.width(), rect.height(), int(geometry.maximized))
    return ",".join(str(value) for value in values)


def decode_geometry(text: str | None) -> WindowGeometry | None:
    """Lê o texto salvo; None se estiver ausente ou num formato desconhecido."""
    if not text:
        return None
    try:
        x, y, width, height, maximized = (int(part) for part in text.split(","))
    except ValueError:
        logger.warning("Tamanho da janela salvo em formato desconhecido: %r", text)
        return None
    if width <= 0 or height <= 0 or maximized not in (0, 1):
        logger.warning("Tamanho da janela salvo inválido: %r", text)
        return None
    return WindowGeometry(QRect(x, y, width, height), bool(maximized))


def fit_on_screens(rect: QRect, screens: Sequence[QRect], primary: QRect, minimum: QSize) -> QRect:
    """Ajusta a área salva às telas de agora.

    O tamanho não passa da área útil da tela principal (nem fica abaixo do mínimo).
    Se o centro da janela não estiver em nenhuma tela (um monitor foi desconectado,
    por exemplo), a janela é centralizada na tela principal.
    """
    width = max(minimum.width(), min(rect.width(), primary.width()))
    height = max(minimum.height(), min(rect.height(), primary.height()))
    fitted = QRect(rect.x(), rect.y(), width, height)
    if any(screen.contains(fitted.center()) for screen in screens):
        return fitted
    return centered(fitted.size(), primary)


def centered(size: QSize, screen: QRect) -> QRect:
    offset = QPoint((screen.width() - size.width()) // 2, (screen.height() - size.height()) // 2)
    return QRect(screen.topLeft() + offset, size)
