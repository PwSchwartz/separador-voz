"""Painel de falantes: quem fala na legenda, com nome, junção, exclusão e "Refazer legendas".

Aparece no resultado de um vídeo processado com a separação por pessoa e no diálogo
"Abrir trabalho anterior…". As legendas são refeitas sem processar o áudio de novo; as
escolhas ficam guardadas no trabalho.json da pasta.
"""

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from separador.errors import SeparadorError
from separador.formatting import format_duration
from separador.gui.clip_player import ClipPlayer
from separador.gui.rebuild_controller import RebuildController
from separador.gui.widgets import secondary_label, wrappable_path
from separador.models import (
    ProgressEvent,
    RebuildResult,
    SavedJob,
    SpeakerChoices,
    SpeakerSummary,
)
from separador.saved_jobs import speaker_clip_path
from separador.speaker_edits import merged, split, with_included, with_name
from separador.subtitle_rebuild import SubtitleRebuildRunner, summaries_of

HEADERS = ("Na legenda", "Pessoa", "Nome", "Tempo de fala", "Falas", "")
INCLUDE, PERSON, NAME, TIME, COUNT, LISTEN = range(len(HEADERS))
INTRO = (
    "Desmarque quem não deve aparecer, dê nomes e junte as vozes que são de uma pessoa só. "
    "As legendas são refeitas sem processar o áudio de novo."
)
NO_SPEAKERS = (
    "Este vídeo foi processado sem separar as falas por pessoa. “Refazer legendas” monta a "
    "legenda de novo com o que foi guardado."
)
NOBODY = "Marque ao menos uma pessoa."
NO_PLAYER = "Ouvir os trechos só funciona no Windows."
NO_CLIPS = "Não há trechos gravados desta pessoa."
CANCELLED = "Cancelado. As legendas anteriores continuam na pasta."
PROGRESS_STEPS = 1000
# Espaço do botão "Ouvir" além do texto: margem, espaçamento e borda do style.qss, com folga.
_BUTTON_EXTRA_WIDTH = 48
_BUTTON_EXTRA_HEIGHT = 22


def person_label(summary: SpeakerSummary) -> str:
    """ "Pessoa 1" ou, com outras juntadas a ela, "Pessoas 1 + 3"."""
    if len(summary.members) > 1:
        return "Pessoas " + " + ".join(map(str, summary.members))
    return f"Pessoa {summary.number}"


class SpeakersPanel(QWidget):
    """A tabela de pessoas, as ações sobre ela e o botão de refazer, com progresso."""

    rebuilt = Signal(object)  # RebuildResult
    busy_changed = Signal(bool)

    def __init__(
        self,
        folder: Path,
        job: SavedJob,
        rebuilder: SubtitleRebuildRunner,
        player: ClipPlayer,
        show_error: Callable[[QWidget, SeparadorError], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._folder = folder
        self._job = job
        self._player = player
        self._show_error = show_error
        self._choices = job.choices
        self._summaries: list[SpeakerSummary] = []
        self._filling = False
        self._closing = False
        self.controller = RebuildController(rebuilder, self)
        self._build()
        self._connect()
        self._fill()

    # --- Montagem ------------------------------------------------------------------------

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        has_speakers = bool(self._job.speakers)
        layout.addWidget(secondary_label(INTRO if has_speakers else NO_SPEAKERS))
        self.table = QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(list(HEADERS))
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
            | QAbstractItemView.EditTrigger.SelectedClicked
        )
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(NAME, QHeaderView.ResizeMode.Stretch)
        self.table.setVisible(has_speakers)
        layout.addWidget(self.table)
        self.merge_button = QPushButton("Juntar")
        self.merge_button.setToolTip("Junta as pessoas selecionadas: são a mesma voz.")
        self.split_button = QPushButton("Separar")
        self.split_button.setToolTip("Desfaz a junção da pessoa selecionada.")
        self.names_check = QCheckBox("Mostrar o nome de quem fala")
        self.names_check.setToolTip(
            "Escreve o nome no começo da fala quando muda quem fala, como em “[Thom] Olá.” "
            "Útil para quem não ouve o vídeo."
        )
        self.names_check.setChecked(self._choices.show_names)
        actions = QHBoxLayout()
        actions.addWidget(self.merge_button)
        actions.addWidget(self.split_button)
        actions.addStretch()
        actions.addWidget(self.names_check)
        for widget in (self.merge_button, self.split_button, self.names_check):
            widget.setVisible(has_speakers)
        layout.addLayout(actions)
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
        self.cancel_button = QPushButton("Cancelar")
        self.rebuild_button = QPushButton("Refazer legendas")
        self.rebuild_button.setObjectName("primary")
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.rebuild_button)
        layout.addLayout(buttons)

    def _connect(self) -> None:
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.itemSelectionChanged.connect(self._refresh)
        self.merge_button.clicked.connect(self._merge)
        self.split_button.clicked.connect(self._split)
        self.names_check.toggled.connect(self._on_show_names)
        self.rebuild_button.clicked.connect(self._rebuild)
        self.cancel_button.clicked.connect(self._cancel)
        controller = self.controller
        controller.progressed.connect(self._on_progress)
        controller.succeeded.connect(self._on_succeeded)
        controller.failed.connect(self._on_failed)
        controller.cancelled.connect(lambda: self._show_message(CANCELLED))
        controller.busy_changed.connect(self._on_busy_changed)

    # --- Tabela --------------------------------------------------------------------------

    @property
    def choices(self) -> SpeakerChoices:
        return self._choices

    def _fill(self) -> None:
        """Uma linha por pessoa, já com as junções."""
        self._filling = True
        try:
            self._summaries = summaries_of(self._job, self._choices)
            self.table.setRowCount(len(self._summaries))
            for row, summary in enumerate(self._summaries):
                self._fill_row(row, summary)
            self._fit_listen_buttons()
        finally:
            self._filling = False
        self._refresh()

    def _fill_row(self, row: int, summary: SpeakerSummary) -> None:
        group = summary.number
        include = QTableWidgetItem()
        include.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                         | Qt.ItemFlag.ItemIsSelectable)  # fmt: skip
        included = self._choices.is_included(group)
        include.setCheckState(Qt.CheckState.Checked if included else Qt.CheckState.Unchecked)
        self.table.setItem(row, INCLUDE, include)
        self.table.setItem(row, PERSON, _read_only(person_label(summary)))
        self.table.setItem(row, NAME, QTableWidgetItem(self._choices.name_of(group) or ""))
        self.table.setItem(row, TIME, _read_only(format_duration(summary.seconds)))
        self.table.setItem(row, COUNT, _read_only(str(summary.utterances)))
        listen = QPushButton("Ouvir")
        listen.setObjectName("cellButton")  # com margem e espaçamento no style.qss
        clips = self._clips(summary)
        listen.setEnabled(self._player.available and any(clip.is_file() for clip in clips))
        listen.setToolTip(NO_PLAYER if not self._player.available else "" if listen.isEnabled()
                          else NO_CLIPS)  # fmt: skip
        listen.clicked.connect(lambda: self._player.play(clips))
        self.table.setCellWidget(row, LISTEN, listen)

    def _fit_listen_buttons(self) -> None:
        """Coluna e linhas com espaço para o botão: o ajuste automático só mede os textos."""
        metrics = self.table.fontMetrics()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(LISTEN, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(LISTEN, metrics.horizontalAdvance("Ouvir") + _BUTTON_EXTRA_WIDTH)
        rows = self.table.verticalHeader()
        rows.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        rows.setDefaultSectionSize(metrics.height() + _BUTTON_EXTRA_HEIGHT)

    def _clips(self, summary: SpeakerSummary) -> list[Path]:
        return [speaker_clip_path(self._folder, member) for member in summary.members]

    def listen_button(self, row: int) -> QPushButton:
        widget = self.table.cellWidget(row, LISTEN)
        assert isinstance(widget, QPushButton)
        return widget

    def _selected_groups(self) -> list[int]:
        rows = sorted({index.row() for index in self.table.selectionModel().selectedRows()})
        return [self._summaries[row].number for row in rows]

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._filling:
            return
        group = self._summaries[item.row()].number
        if item.column() == INCLUDE:
            checked = item.checkState() == Qt.CheckState.Checked
            self._choices = with_included(self._choices, group, checked)
        elif item.column() == NAME:
            self._choices = with_name(self._choices, group, item.text())
        self._refresh()

    def _merge(self) -> None:
        self._choices = merged(self._choices, self._selected_groups())
        self._fill()

    def _split(self) -> None:
        for group in self._selected_groups():
            self._choices = split(self._choices, group)
        self._fill()

    def _on_show_names(self, checked: bool) -> None:
        self._choices = SpeakerChoices(
            self._choices.merged, self._choices.excluded, self._choices.names, checked
        )

    # --- Refazer -------------------------------------------------------------------------

    def _rebuild(self) -> None:
        self._player.stop()
        self.progress_bar.setValue(0)
        self._show_message("Preparando…")
        self.controller.start(self._folder, self._choices)

    def _cancel(self) -> None:
        self.cancel_button.setEnabled(False)
        self._show_message("Cancelando…")
        self.controller.cancel()

    def _on_progress(self, event: object) -> None:
        assert isinstance(event, ProgressEvent)
        self.progress_bar.setValue(round(event.overall * PROGRESS_STEPS))
        if self.cancel_button.isEnabled():
            self._show_message(event.message)

    def _on_succeeded(self, result: object) -> None:
        assert isinstance(result, RebuildResult)
        files = [result.subtitle_path, result.translated_path]
        names = ", ".join(path.name for path in files if path is not None)
        warnings = "\n".join(f"Aviso: {warning}" for warning in result.warnings)
        self._show_message(f"Legendas refeitas: {names} ({result.cue_count} blocos).", warnings)
        self.rebuilt.emit(result)

    def _on_failed(self, error: object) -> None:
        assert isinstance(error, SeparadorError)
        self._show_message(error.user_message)
        if not self._closing:
            self._show_error(self, error)

    def _on_busy_changed(self, busy: bool) -> None:
        self._refresh()
        self.busy_changed.emit(busy)

    def _refresh(self) -> None:
        busy = self.controller.busy
        groups = self._selected_groups() if self._summaries else []
        merged_selected = any(
            len(self._summaries[row].members) > 1
            for row in {index.row() for index in self.table.selectionModel().selectedRows()}
        )
        nobody = bool(self._summaries) and not any(
            self._choices.is_included(summary.number) for summary in self._summaries
        )
        self.table.setEnabled(not busy)
        self.merge_button.setEnabled(not busy and len(groups) >= 2)
        self.split_button.setEnabled(not busy and merged_selected)
        self.names_check.setEnabled(not busy)
        self.rebuild_button.setEnabled(not busy and not nobody)
        self.rebuild_button.setToolTip(NOBODY if nobody else "")
        self.progress_bar.setVisible(busy)
        self.cancel_button.setVisible(busy)
        self.cancel_button.setEnabled(busy)

    def _show_message(self, text: str, warnings: str = "") -> None:
        self.message.setText(text)
        self.message.setVisible(bool(text))
        self.warnings_label.setText(warnings)
        self.warnings_label.setVisible(bool(warnings))

    def stop_for_closing(self) -> None:
        """Para o som e pede o cancelamento, sem esperar (a janela fecha quando parar)."""
        self._closing = True
        self._player.stop()
        self.controller.cancel()

    def shutdown(self) -> None:
        """Para o som e o que estiver sendo refeito (antes de apagar o painel)."""
        self._closing = True
        self._player.stop()
        self.controller.shutdown()


def _read_only(text: str) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
    return item


class SpeakersDialog(QDialog):
    """O painel de um trabalho aberto pelo menu "Abrir trabalho anterior…"."""

    def __init__(
        self,
        folder: Path,
        job: SavedJob,
        rebuilder: SubtitleRebuildRunner,
        player: ClipPlayer,
        show_error: Callable[[QWidget, SeparadorError], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._close_when_idle = False
        self.setWindowTitle(f"Falantes — {job.video_name or folder.name}")
        self.setMinimumSize(640, 420)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(12)
        layout.addWidget(secondary_label(wrappable_path(folder)))
        self.panel = SpeakersPanel(folder, job, rebuilder, player, show_error, self)
        layout.addWidget(self.panel)
        self.close_button = QPushButton("Fechar")
        self.close_button.setAutoDefault(False)
        self.close_button.clicked.connect(self.reject)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(self.close_button)
        layout.addLayout(row)
        self.panel.busy_changed.connect(self._on_busy_changed)

    def _on_busy_changed(self, busy: bool) -> None:
        if not busy and self._close_when_idle:
            self.reject()

    def reject(self) -> None:
        """Fechar enquanto refaz cancela, espera parar e só então fecha."""
        if self.panel.controller.busy:
            self._close_when_idle = True
            self.panel.stop_for_closing()
            return
        self.panel.shutdown()
        super().reject()
