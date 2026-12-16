"""Diálogo "Traduzir legenda existente…": um .srt corrigido à mão vira outro idioma."""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from separador import config
from separador.errors import SeparadorError
from separador.gui.translate_controller import TranslateController
from separador.gui.widgets import (
    GlossaryCombo,
    NaturalTranslationChoice,
    secondary_label,
    wrappable_path,
)
from separador.models import (
    Device,
    Glossary,
    ProgressEvent,
    SubtitleRules,
    SubtitleTranslationJob,
    SubtitleTranslationResult,
)
from separador.translation_job import SubtitleTranslationRunner

INTRO = (
    "Traduz uma legenda .srt que já existe, como uma corrigida à mão. A tradução é gravada ao "
    "lado dela, com os mesmos tempos, e a original não muda."
)
NO_FILE = "Nenhuma legenda escolhida."
CANCELLED = "Tradução cancelada."
SKIPPED = "Nada foi gravado."
PROGRESS_STEPS = 1000


@dataclass(frozen=True, slots=True)
class TranslateOptions:
    """Valores da janela principal com que o diálogo começa."""

    target_language: str | None = None
    natural: bool = False
    natural_problem: str | None = None  # por que a tradução natural não está disponível
    device: Device = Device.AUTO
    rules: SubtitleRules = field(default_factory=SubtitleRules)
    start_dir: Path | None = None
    glossaries: tuple[Glossary, ...] = ()
    glossary: str | None = None  # nome do que começa escolhido


class TranslateDialogPrompts(Protocol):
    """O que o diálogo pede ao sistema (a classe Dialogs, ou uma falsa nos testes)."""

    def choose_subtitle(self, parent: QWidget, start: Path | None) -> Path | None: ...

    def open_folder(self, folder: Path) -> None: ...


class TranslateDialog(QDialog):
    """Escolha do arquivo e dos idiomas, progresso e resultado."""

    def __init__(
        self,
        translator: SubtitleTranslationRunner,
        options: TranslateOptions,
        prompts: TranslateDialogPrompts,
        show_error: Callable[[QWidget, SeparadorError], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._options = options
        self._prompts = prompts
        self._show_error = show_error
        self._file: Path | None = None
        self._output: Path | None = None
        self._close_when_idle = False
        self.controller = TranslateController(translator, self)
        self.setWindowTitle("Traduzir legenda existente")
        self.setMinimumWidth(560)
        self._build()
        self._connect()
        self._refresh()

    # --- Montagem ----------------------------------------------------------------------

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)
        layout.addWidget(secondary_label(INTRO))
        self.choose_button = QPushButton("Escolher legenda")
        self.file_label = secondary_label(NO_FILE)
        layout.addWidget(self.choose_button)
        layout.addWidget(self.file_label)
        layout.addLayout(self._build_form())
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setVisible(False)
        self.warnings_label = QLabel()
        self.warnings_label.setProperty("role", "warning")
        self.warnings_label.setWordWrap(True)
        self.warnings_label.setVisible(False)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, PROGRESS_STEPS)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.message)
        layout.addWidget(self.warnings_label)
        layout.addWidget(self.progress_bar)
        layout.addLayout(self._build_buttons())

    def _build_form(self) -> QFormLayout:
        self.source_combo = QComboBox()
        self.source_combo.addItem("Descobrir pelo texto", None)
        self.target_combo = QComboBox()
        for code, name in config.SPOKEN_LANGUAGES.items():
            self.source_combo.addItem(name, code)
            self.target_combo.addItem(name, code)
        if self._options.target_language is not None:
            index = self.target_combo.findData(self._options.target_language)
            self.target_combo.setCurrentIndex(index)
        self.natural = NaturalTranslationChoice()
        self.natural.set_wanted(self._options.natural)
        self.glossary_combo = GlossaryCombo()
        self.glossary_combo.set_glossaries(self._options.glossaries, self._options.glossary)
        form = QFormLayout()
        form.setVerticalSpacing(12)
        form.addRow("Idioma da legenda", self.source_combo)
        form.addRow("Traduzir para", self.target_combo)
        form.addRow(self.natural)
        form.addRow("Glossário", self.glossary_combo)
        return form

    def _build_buttons(self) -> QHBoxLayout:
        self.open_folder_button = QPushButton("Abrir pasta")
        self.cancel_button = QPushButton("Cancelar")
        self.close_button = QPushButton("Fechar")
        self.translate_button = QPushButton("Traduzir")
        self.translate_button.setObjectName("primary")
        buttons = QHBoxLayout()
        buttons.addWidget(self.open_folder_button)
        buttons.addStretch()
        for button in (self.cancel_button, self.close_button, self.translate_button):
            buttons.addWidget(button)
        for button in (self.open_folder_button, self.cancel_button, self.close_button):
            button.setAutoDefault(False)
        return buttons

    def _connect(self) -> None:
        self.choose_button.clicked.connect(self._choose_file)
        self.translate_button.clicked.connect(self._translate)
        self.cancel_button.clicked.connect(self._cancel)
        self.close_button.clicked.connect(self.reject)
        self.open_folder_button.clicked.connect(self._open_folder)
        controller = self.controller
        controller.progressed.connect(self._on_progress)
        controller.succeeded.connect(self._on_succeeded)
        controller.failed.connect(self._on_failed)
        controller.cancelled.connect(lambda: self._show_message(CANCELLED))
        controller.busy_changed.connect(self._on_busy_changed)

    # --- Ações -------------------------------------------------------------------------

    def _choose_file(self) -> None:
        start = self._file.parent if self._file is not None else self._options.start_dir
        path = self._prompts.choose_subtitle(self, start)
        if path is None:
            return
        self._file = path
        self._output = None
        self.file_label.setText(wrappable_path(path))
        self._show_message("")
        self._refresh()

    def _translate(self) -> None:
        if self._file is None:
            return
        self._output = None
        self.progress_bar.setValue(0)
        self._show_message("Preparando…")
        self.controller.start(self._job(self._file))

    def _job(self, path: Path) -> SubtitleTranslationJob:
        return SubtitleTranslationJob(
            input_path=path,
            target_language=self.target_combo.currentData(),
            source_language=self.source_combo.currentData(),
            quality=self.natural.quality(),
            device=self._options.device,
            subtitle_rules=self._options.rules,
            glossary=self.glossary_combo.glossary(),
        )

    def _cancel(self) -> None:
        self.cancel_button.setEnabled(False)
        self._show_message("Cancelando…")
        self.controller.cancel()

    def _open_folder(self) -> None:
        if self._output is not None:
            self._prompts.open_folder(self._output.parent)

    # --- Andamento ---------------------------------------------------------------------

    def _on_progress(self, event: object) -> None:
        assert isinstance(event, ProgressEvent)
        self.progress_bar.setValue(round(event.overall * PROGRESS_STEPS))
        if self.cancel_button.isEnabled():  # senão, já mostra "Cancelando…"
            self._show_message(event.message)

    def _on_succeeded(self, result: object) -> None:
        assert isinstance(result, SubtitleTranslationResult)
        self._output = result.output_path
        done = SKIPPED if self._output is None else f"Legenda gravada: {self._output.name}"
        self._show_message(done, "\n".join(f"Aviso: {warning}" for warning in result.warnings))

    def _on_failed(self, error: object) -> None:
        assert isinstance(error, SeparadorError)
        self._show_message(error.user_message)
        if not self._close_when_idle:
            self._show_error(self, error)

    def _on_busy_changed(self, busy: bool) -> None:
        self._refresh()
        if not busy and self._close_when_idle:
            self.reject()

    def _refresh(self) -> None:
        busy = self.controller.busy
        for widget in (
            self.choose_button, self.source_combo, self.target_combo, self.glossary_combo
        ):  # fmt: skip
            widget.setEnabled(not busy)
        self.natural.set_availability(not busy, self._options.natural_problem)
        self.translate_button.setEnabled(not busy and self._file is not None)
        self.progress_bar.setVisible(busy)
        self.cancel_button.setVisible(busy)
        self.cancel_button.setEnabled(busy)
        self.open_folder_button.setVisible(not busy and self._output is not None)

    def _show_message(self, text: str, warnings: str = "") -> None:
        self.message.setText(text)
        self.message.setVisible(bool(text))
        self.warnings_label.setText(warnings)
        self.warnings_label.setVisible(bool(warnings))

    # --- Janela ------------------------------------------------------------------------

    def reject(self) -> None:
        """Fechar durante a tradução cancela, espera ela parar e só então fecha."""
        if self.controller.busy:
            self._close_when_idle = True
            self._cancel()
            return
        self.controller.shutdown()
        super().reject()
