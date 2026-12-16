"""Diálogo "Editar glossários…": criar, renomear, apagar, editar os termos e trocar CSV.

Cada mudança é gravada na hora; não há botão de salvar para esquecer.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from separador.errors import SeparadorError
from separador.glossaries.csv_file import join_variants, read_csv, split_variants, write_csv
from separador.glossaries.store import GlossaryStore, filename_for, merged_entries, unused_name
from separador.gui.widgets import secondary_label
from separador.models import Glossary, GlossaryEntry

INTRO = (
    "Um glossário para cada jogo, com os nomes e termos dele. Eles ajudam o reconhecimento da "
    "fala, corrigem a legenda e são respeitados na tradução."
)
HINT = (
    "Separe as variações por vírgula. Sem tradução, o termo fica igual na legenda traduzida. "
    "Deixe no começo da lista os nomes mais falados."
)
HEADERS = ("Termo correto", "Variações erradas (opcional)", "Tradução (opcional)")
NO_GLOSSARY = "Crie um glossário ou importe um arquivo CSV."
ROWS_WITHOUT_TERM = "As linhas sem o termo correto não são salvas."
TERM, VARIANTS, TRANSLATION = range(3)


class GlossariesDialogPrompts(Protocol):
    """O que o diálogo pergunta (a classe Dialogs, ou uma falsa nos testes)."""

    def ask_glossary_name(self, parent: QWidget, title: str, current: str) -> str | None: ...

    def confirm_delete_glossary(self, parent: QWidget, name: str) -> bool: ...

    def choose_csv(self, parent: QWidget) -> Path | None: ...

    def choose_csv_to_save(self, parent: QWidget, filename: str) -> Path | None: ...


class GlossariesDialog(QDialog):
    """Os glossários à esquerda e os termos do escolhido à direita.

    `active` é o nome do glossário em uso: acompanha a criação, a mudança de nome e a exclusão.
    """

    def __init__(
        self,
        store: GlossaryStore,
        active: str | None,
        prompts: GlossariesDialogPrompts,
        show_error: Callable[[QWidget, SeparadorError], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._store = store
        self._prompts = prompts
        self._show_error = show_error
        self._loading = False  # preenchendo a tabela: as mudanças não são edições
        self.active = active
        self.setWindowTitle("Glossários")
        self.resize(900, 560)
        self._build()
        self._connect()
        self._reload(active)

    # --- Montagem ----------------------------------------------------------------------

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)
        layout.addWidget(secondary_label(INTRO))
        panes = QHBoxLayout()
        panes.setSpacing(18)
        panes.addLayout(self._build_list(), 1)
        panes.addLayout(self._build_terms(), 3)
        layout.addLayout(panes, 1)
        self.message = QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        self.import_button = QPushButton("Importar CSV…")
        self.export_button = QPushButton("Exportar CSV…")
        self.close_button = QPushButton("Fechar")
        self.close_button.setObjectName("primary")
        buttons = QHBoxLayout()
        buttons.addWidget(self.import_button)
        buttons.addWidget(self.export_button)
        buttons.addStretch()
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)
        for button in self.findChildren(QPushButton):  # o Enter confirma a célula, não um botão
            button.setAutoDefault(False)

    def _build_list(self) -> QVBoxLayout:
        self.list = QListWidget()
        self.new_button = QPushButton("Novo")
        self.rename_button = QPushButton("Renomear")
        self.delete_button = QPushButton("Apagar")
        buttons = QHBoxLayout()
        for button in (self.new_button, self.rename_button, self.delete_button):
            buttons.addWidget(button)
        column = QVBoxLayout()
        column.addWidget(self.list)
        column.addLayout(buttons)
        return column

    def _build_terms(self) -> QVBoxLayout:
        self.table = QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(list(HEADERS))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.add_button = QPushButton("Adicionar termo")
        self.remove_button = QPushButton("Remover termo")
        buttons = QHBoxLayout()
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.remove_button)
        buttons.addStretch()
        column = QVBoxLayout()
        column.addWidget(self.table)
        column.addWidget(secondary_label(HINT))
        column.addLayout(buttons)
        return column

    def _connect(self) -> None:
        self.list.currentItemChanged.connect(self._show_terms)
        self.table.itemChanged.connect(self._save_terms)
        self.table.itemSelectionChanged.connect(self._refresh_buttons)
        self.new_button.clicked.connect(self._create)
        self.rename_button.clicked.connect(self._rename)
        self.delete_button.clicked.connect(self._delete)
        self.add_button.clicked.connect(self._add_term)
        self.remove_button.clicked.connect(self._remove_terms)
        self.import_button.clicked.connect(self._import)
        self.export_button.clicked.connect(self._export)
        self.close_button.clicked.connect(self.accept)

    # --- Lista de glossários --------------------------------------------------------------

    def selected_name(self) -> str | None:
        """Nome do glossário mostrado na tabela."""
        item = self.list.currentItem()
        return item.text() if item is not None else None

    def _reload(self, name: str | None) -> None:
        """Lê os glossários e mostra o de nome `name` ou, sem ele, o primeiro."""
        names = [glossary.name for glossary in self._store.load_all()]
        self.list.blockSignals(True)
        self.list.clear()
        self.list.addItems(names)
        if names:
            self.list.setCurrentRow(names.index(name) if name in names else 0)
        self.list.blockSignals(False)
        self._show_terms()

    def _create(self) -> None:
        name = self._prompts.ask_glossary_name(self, "Novo glossário", "")
        if name is None:
            return
        try:
            glossary = Glossary(name)
            self._store.create(glossary)
        except SeparadorError as error:
            self._show_error(self, error)
            return
        self.active = glossary.name
        self._reload(glossary.name)
        self._add_term()

    def _rename(self) -> None:
        current = self.selected_name()
        if current is None:
            return
        name = self._prompts.ask_glossary_name(self, "Renomear glossário", current)
        if name is None or name.strip() == current:
            return
        try:
            renamed = self._store.rename(current, name)
        except SeparadorError as error:
            self._show_error(self, error)
            return
        if self.active == current:
            self.active = renamed.name
        self._reload(renamed.name)

    def _delete(self) -> None:
        name = self.selected_name()
        if name is None or not self._prompts.confirm_delete_glossary(self, name):
            return
        try:
            self._store.delete(name)
        except SeparadorError as error:
            self._show_error(self, error)
            return
        if self.active == name:
            self.active = None
        self._reload(None)

    # --- Termos -----------------------------------------------------------------------------

    def _show_terms(self) -> None:
        name = self.selected_name()
        glossary = self._store.find(name) if name is not None else None
        self._loading = True
        self.table.setRowCount(0)
        for entry in glossary.entries if glossary is not None else ():
            self._append_row(entry.term, join_variants(entry.variants), entry.translation or "")
        self._loading = False
        self.message.setText("" if name is not None else NO_GLOSSARY)
        self._refresh_buttons()

    def _append_row(self, *texts: str) -> int:
        row = self.table.rowCount()
        self.table.insertRow(row)
        for column in range(len(HEADERS)):
            text = texts[column] if column < len(texts) else ""
            self.table.setItem(row, column, QTableWidgetItem(text))
        return row

    def _add_term(self) -> None:
        self._loading = True
        row = self._append_row()
        self._loading = False
        self.table.setCurrentCell(row, TERM)
        self.table.edit(self.table.currentIndex())

    def _remove_terms(self) -> None:
        rows = {index.row() for index in self.table.selectionModel().selectedRows()}
        for row in sorted(rows, reverse=True):
            self.table.removeRow(row)
        self._save_terms()
        self._refresh_buttons()

    def _cell(self, row: int, column: int) -> str:
        item = self.table.item(row, column)
        return item.text().strip() if item is not None else ""

    def entries(self) -> tuple[GlossaryEntry, ...]:
        """Os termos da tabela; as linhas sem o termo correto ficam de fora."""
        return merged_entries(
            GlossaryEntry(
                self._cell(row, TERM),
                split_variants(self._cell(row, VARIANTS)),
                self._cell(row, TRANSLATION) or None,
            )
            for row in range(self.table.rowCount())
            if self._cell(row, TERM)
        )

    def _save_terms(self) -> None:
        name = self.selected_name()
        if self._loading or name is None:
            return
        try:
            self._store.save(Glossary(name, self.entries()))
        except SeparadorError as error:
            self._show_error(self, error)
            return
        self.message.setText(ROWS_WITHOUT_TERM if self._has_rows_without_term() else "")

    def _has_rows_without_term(self) -> bool:
        return any(
            not self._cell(row, TERM)
            and (self._cell(row, VARIANTS) or self._cell(row, TRANSLATION))
            for row in range(self.table.rowCount())
        )

    # --- CSV --------------------------------------------------------------------------------

    def _import(self) -> None:
        path = self._prompts.choose_csv(self)
        if path is None:
            return
        try:
            glossary = read_csv(path)
            taken = [item.name for item in self._store.load_all()]
            glossary = Glossary(unused_name(glossary.name, taken), glossary.entries)
            self._store.create(glossary)
        except SeparadorError as error:
            self._show_error(self, error)
            return
        self.active = glossary.name
        self._reload(glossary.name)
        self.message.setText(
            f"“{path.name}” importado como “{glossary.name}”, com {len(glossary.entries)} termo(s)."
        )

    def _export(self) -> None:
        name = self.selected_name()
        if name is None:
            return
        path = self._prompts.choose_csv_to_save(self, f"{filename_for(name)}.csv")
        if path is None:
            return
        try:
            write_csv(self._store.get(name), path)
        except SeparadorError as error:
            self._show_error(self, error)
            return
        self.message.setText(f"Glossário gravado em “{path.name}”.")

    # --- Janela -----------------------------------------------------------------------------

    def _refresh_buttons(self) -> None:
        chosen = self.selected_name() is not None
        for widget in (
            self.rename_button, self.delete_button, self.table, self.add_button,
            self.export_button,
        ):  # fmt: skip
            widget.setEnabled(chosen)
        self.remove_button.setEnabled(chosen and bool(self.table.selectedItems()))

    def done(self, result: int) -> None:
        """Confirma a célula que ainda está sendo editada antes de fechar."""
        self.table.setCurrentCell(-1, -1)
        super().done(result)
