"""Widgets da janela: só exibem dados e emitem sinais (a lógica fica no controller).

A aparência vem do style.qss, por objectName e propriedades dinâmicas ("role",
"state", "dragging"); nada de cores no código.
"""

from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

from PySide6.QtCore import QMimeData, Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDropEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from separador import config
from separador.models import Glossary, StepName, TranslationQuality


def set_style_property(widget: QWidget, name: str, value: object) -> None:
    """Muda uma propriedade usada no QSS e reaplica o estilo do widget."""
    widget.setProperty(name, value)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def secondary_label(text: str = "") -> QLabel:
    """Rótulo em texto secundário, com quebra de linha."""
    label = QLabel(text)
    label.setProperty("role", "secondary")
    label.setWordWrap(True)
    return label


def wrappable_path(path: Path) -> str:
    """Caminho com quebras invisíveis depois das barras, para quebrar a linha em pastas longas."""
    return str(path).replace("\\", "\\\u200b").replace("/", "/\u200b")


def is_supported_video(path: Path) -> bool:
    return path.suffix.lower() in config.SUPPORTED_VIDEO_EXTENSIONS


class Card(QFrame):
    """Cartão com título numerado ("1  Vídeo") e um corpo vertical."""

    def __init__(self, title: str, number: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 18)
        layout.setSpacing(10)
        header = QHBoxLayout()
        header.setSpacing(10)
        if number:
            number_label = QLabel(number)
            number_label.setObjectName("cardNumber")
            header.addWidget(number_label)
        title_label = QLabel(title)
        title_label.setObjectName("cardTitle")
        header.addWidget(title_label)
        header.addStretch()
        layout.addLayout(header)
        self.body = layout

    def add(self, item: QWidget | QLayout) -> None:
        if isinstance(item, QLayout):
            self.body.addLayout(item)
        else:
            self.body.addWidget(item)


class DropArea(QFrame):
    """Área para arrastar e soltar um vídeo; emite `file_dropped(Path)`."""

    file_dropped = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("dropArea")
        self.setAcceptDrops(True)
        self.setMinimumHeight(96)
        layout = QVBoxLayout(self)
        title = QLabel("Arraste o vídeo para cá")
        title.setObjectName("dropTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        extensions = " ".join(config.SUPPORTED_VIDEO_EXTENSIONS)
        hint = secondary_label(f"ou use o botão abaixo · {extensions}")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addStretch()
        layout.addWidget(title)
        layout.addWidget(hint)
        layout.addStretch()

    @staticmethod
    def video_from(mime: QMimeData) -> Path | None:
        """O primeiro arquivo de vídeo suportado entre os itens arrastados."""
        for url in mime.urls():
            if url.isLocalFile():
                path = Path(url.toLocalFile())
                if is_supported_video(path):
                    return path
        return None

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802 - nome definido pelo Qt
        if self.video_from(event.mimeData()) is not None:
            set_style_property(self, "dragging", True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:  # noqa: N802 - nome definido pelo Qt
        set_style_property(self, "dragging", False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802 - nome definido pelo Qt
        set_style_property(self, "dragging", False)
        path = self.video_from(event.mimeData())
        if path is None:
            event.ignore()
            return
        event.acceptProposedAction()
        self.file_dropped.emit(path)


class SegmentedChoice(QWidget):
    """Botões alternados (um marcado por vez); emite `changed()` ao trocar."""

    changed = Signal()

    def __init__(
        self, options: Sequence[tuple[str, object]], parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setObjectName("segmented")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._group = QButtonGroup(self)
        self._values: list[object] = []
        for position, (label, value) in enumerate(options):
            button = QPushButton(label)
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            edge = "first" if position == 0 else "last" if position == len(options) - 1 else ""
            button.setProperty("segment", edge)
            self._group.addButton(button, position)
            self._values.append(value)
            layout.addWidget(button)
        self._group.idToggled.connect(self._on_toggled)

    def _on_toggled(self, button_id: int, checked: bool) -> None:
        if checked:
            self.changed.emit()

    def value(self) -> object:
        return self._values[max(self._group.checkedId(), 0)]

    def set_value(self, value: object) -> None:
        button = self._group.button(self._values.index(value))
        button.setChecked(True)

    def button_for(self, value: object) -> QPushButton:
        button = self._group.button(self._values.index(value))
        assert isinstance(button, QPushButton)
        return button


class NaturalTranslationChoice(QWidget):
    """Caixa "Tradução natural", com o motivo embaixo quando ela não está disponível.

    A escolha do usuário (`wanted_quality`) é lembrada mesmo com a caixa desabilitada, que
    aparece desmarcada: o que vale agora é `quality`.
    """

    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.check = QCheckBox(config.NATURAL_TRANSLATION_LABEL)
        self.reason = secondary_label()
        self.reason.setVisible(False)
        layout.addWidget(self.check)
        layout.addWidget(self.reason)
        self._wanted = False
        self._allowed = True
        self.check.clicked.connect(self._on_clicked)

    def set_wanted(self, wanted: bool) -> None:
        """Escolha vinda das preferências (não emite `changed`)."""
        self._wanted = wanted
        self.check.setChecked(wanted and self._allowed)

    def set_availability(self, enabled: bool, problem: str | None, checking: bool = False) -> None:
        """`problem` é o motivo de não estar disponível.

        `checking` diz que o hardware ainda está sendo verificado: a escolha vale, e quem
        confere é o pipeline.
        """
        self._allowed = problem is None or checking
        self.check.setEnabled(enabled and problem is None)
        self.check.setChecked(self._wanted and self._allowed)
        self.reason.setText(problem or "")
        self.reason.setVisible(problem is not None)

    def quality(self) -> TranslationQuality:
        """Qualidade a usar agora."""
        return _quality(self._wanted and self._allowed)

    def wanted_quality(self) -> TranslationQuality:
        """Qualidade escolhida pelo usuário, mesmo que não esteja disponível."""
        return _quality(self._wanted)

    def _on_clicked(self, checked: bool) -> None:
        self._wanted = checked
        self.changed.emit()


class GlossaryCombo(QComboBox):
    """Caixa "Glossário": "Nenhum" e os glossários do usuário."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._glossaries: tuple[Glossary, ...] = ()
        self.set_glossaries((), None)

    def set_glossaries(self, glossaries: Sequence[Glossary], selected: str | None) -> None:
        """Troca a lista; um `selected` que não existe mais vira "Nenhum"."""
        self._glossaries = tuple(glossaries)
        names = [glossary.name for glossary in glossaries]
        self.clear()
        self.addItem("Nenhum")
        self.addItems(names)
        self.setCurrentIndex(names.index(selected) + 1 if selected in names else 0)

    def glossary(self) -> Glossary | None:
        """O glossário escolhido, ou None em "Nenhum"."""
        index = self.currentIndex()
        return self._glossaries[index - 1] if index > 0 else None


def _quality(natural: bool) -> TranslationQuality:
    return TranslationQuality.NATURAL if natural else TranslationQuality.STANDARD


class StepState(StrEnum):
    """Estado de uma etapa no cartão de progresso."""

    WAITING = "waiting"
    RUNNING = "running"
    DONE = "done"
    SKIPPED = "skipped"
    INTERRUPTED = "interrupted"


# Etapas que ficam escondidas se não vão rodar (as outras aparecem como ignoradas).
OPTIONAL_STEPS: frozenset[StepName] = frozenset({StepName.DOWNLOAD_MODELS, StepName.DIARIZE})
STEP_TITLES: dict[StepName, str] = {
    StepName.DOWNLOAD_MODELS: "Baixar modelos",
    StepName.EXTRACT_AUDIO: "Extrair o áudio",
    StepName.SEPARATE: "Separar voz e fundo",
    StepName.TRANSCRIBE: "Transcrever a fala",
    StepName.DIARIZE: "Separar as falas por pessoa",
    StepName.BUILD_SUBTITLES: "Montar as legendas",
    StepName.TRANSLATE: "Traduzir a legenda",
    StepName.EXPORT: "Gravar os arquivos",
}
STEP_ICONS: dict[StepState, str] = {
    StepState.WAITING: "○",
    StepState.RUNNING: "●",
    StepState.DONE: "✓",
    StepState.SKIPPED: "–",
    StepState.INTERRUPTED: "✕",
}
STEP_HINTS: dict[StepState, str] = {
    StepState.WAITING: "aguardando",
    StepState.RUNNING: "em andamento",
    StepState.DONE: "concluída",
    StepState.SKIPPED: "ignorada",
    StepState.INTERRUPTED: "interrompida",
}


class StepList(QWidget):
    """Lista das etapas com ícone de estado; as de OPTIONAL_STEPS só aparecem ao rodar."""

    def __init__(self, steps: Sequence[StepName], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setHorizontalSpacing(10)
        layout.setVerticalSpacing(6)
        self._steps = tuple(steps)
        self._icons: dict[StepName, QLabel] = {}
        self._titles: dict[StepName, QLabel] = {}
        self._states: dict[StepName, StepState] = {}
        for row, step in enumerate(self._steps):
            icon = QLabel()
            icon.setObjectName("stepIcon")
            icon.setFixedWidth(18)
            icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
            title = QLabel(STEP_TITLES[step])
            title.setObjectName("stepTitle")
            layout.addWidget(icon, row, 0)
            layout.addWidget(title, row, 1)
            self._icons[step] = icon
            self._titles[step] = title
            self.set_state(step, StepState.WAITING)
        layout.setColumnStretch(1, 1)

    def state(self, step: StepName) -> StepState:
        return self._states[step]

    def set_state(self, step: StepName, state: StepState) -> None:
        self._states[step] = state
        self._icons[step].setText(STEP_ICONS[state])
        self._icons[step].setToolTip(STEP_HINTS[state])
        set_style_property(self._icons[step], "state", state.value)
        set_style_property(self._titles[step], "state", state.value)
        hidden = step in OPTIONAL_STEPS and state is StepState.SKIPPED
        self._icons[step].setVisible(not hidden)
        self._titles[step].setVisible(not hidden)

    def reset(self, to_run: Sequence[StepName]) -> None:
        """As etapas que vão rodar ficam aguardando; as outras, ignoradas."""
        for step in self._steps:
            self.set_state(step, StepState.WAITING if step in to_run else StepState.SKIPPED)

    def advance_to(self, current: StepName) -> None:
        """Marca as etapas anteriores como concluídas e a atual como em andamento."""
        reached = False
        for step in self._steps:
            if self._states[step] is StepState.SKIPPED and step != current:
                continue
            if step == current:
                reached = True
                self.set_state(step, StepState.RUNNING)
            elif not reached:
                self.set_state(step, StepState.DONE)

    def finish(self) -> None:
        for step in self._steps:
            if self._states[step] is not StepState.SKIPPED:
                self.set_state(step, StepState.DONE)

    def interrupt(self) -> None:
        for step in self._steps:
            if self._states[step] is StepState.RUNNING:
                self.set_state(step, StepState.INTERRUPTED)
