"""Janela principal: monta os cartões e liga os widgets ao controller."""

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from PySide6.QtCore import QElapsedTimer, QSize, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QGuiApplication, QResizeEvent
from PySide6.QtWidgets import (
    QBoxLayout,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from separador import config
from separador.errors import PreferencesError, SeparadorError
from separador.formatting import format_bytes, format_corrections
from separador.glossaries.store import GlossaryStore
from separador.gui.clip_player import ClipPlayer, SystemClipPlayer
from separador.gui.controller import (
    DISPLAYED_STEPS,
    Controller,
    ScreenState,
    steps_to_run,
    track_options,
    validation_problem,
)
from separador.gui.dialogs import Dialogs
from separador.gui.speakers_panel import SpeakersPanel
from separador.gui.translate_dialog import TranslateOptions
from separador.gui.update_banner import UpdateBanner
from separador.gui.widgets import (
    Card,
    DropArea,
    GlossaryCombo,
    NaturalTranslationChoice,
    SegmentedChoice,
    StepList,
    secondary_label,
    set_style_property,
    wrappable_path,
)
from separador.gui.window_state import (
    WindowGeometry,
    decode_geometry,
    encode_geometry,
    fit_on_screens,
)
from separador.model_manager import ModelManager, speaker_models_bytes
from separador.models import (
    Device,
    JobResult,
    MediaInfo,
    OutputSelection,
    Precision,
    ProgressEvent,
    SubtitleRules,
    TranslationQuality,
    UpdateCheck,
    UpdateStatus,
)
from separador.preferences import (
    OutputMode,
    UserPreferences,
    load_preferences,
    save_preferences,
)
from separador.saved_jobs import load_job, output_folder_of
from separador.subtitle_rebuild import SubtitleRebuilder, SubtitleRebuildRunner
from separador.translation_job import SubtitleTranslationRunner, SubtitleTranslator
from separador.updates import is_check_due

logger = logging.getLogger(__name__)

SUBTITLE = "Voz, fundo e legenda .srt para editar no Vegas"
STACK_BELOW_WIDTH = 940  # abaixo desta largura, as colunas ficam uma sobre a outra
MINIMUM_SIZE = (520, 640)
INITIAL_SIZE = (1120, 860)
PROGRESS_STEPS = 1000  # resolução da barra de progresso
CHECKING_GPU = "Verificando GPU…"
SPEAKERS_HINT = (
    "Começa outro bloco quando muda quem fala. Em teste: confira o resultado. Na primeira vez, "
    f"baixa cerca de {format_bytes(speaker_models_bytes())}."
)
DEVICE_LABELS: dict[Device, str] = {Device.CUDA: "GPU (CUDA)", Device.CPU: "CPU"}
PRECISION_OPTIONS: list[tuple[str, object]] = [
    ("Rápida", Precision.FAST),
    ("Equilibrada", Precision.BALANCED),
    ("Máxima", Precision.MAX),
]


def format_clock(seconds: float) -> str:
    """Tempo no formato M:SS ou H:MM:SS."""
    hours, rest = divmod(round(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def format_seconds(seconds: float) -> str:
    """Tempo legível: "7,3 s" ou "2 min 05 s"."""
    if seconds < 60:
        return f"{seconds:.1f} s".replace(".", ",")
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest:02d} s"


def existing_dir(path: Path | None) -> Path | None:
    """A pasta, se ela ainda existir."""
    return path if path is not None and path.is_dir() else None


class MainWindow(QMainWindow):
    """Tela de um vídeo por vez: escolher, configurar, processar e ver o resultado."""

    def __init__(
        self,
        controller: Controller,
        dialogs: Dialogs | None = None,
        log_path: Path | None = None,
        parent: QWidget | None = None,
        persist: bool = True,
        models: ModelManager | None = None,
        subtitle_translator: SubtitleTranslationRunner | None = None,
        glossaries: GlossaryStore | None = None,
        rebuilder: SubtitleRebuildRunner | None = None,
        player: ClipPlayer | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        """`persist=False` lê as preferências mas nunca as grava (usado no --autoteste)."""
        super().__init__(parent)
        self._controller = controller
        self._dialogs = dialogs or Dialogs()
        self._log_path = log_path
        self._models = models or ModelManager()
        self._subtitle_translator = subtitle_translator or SubtitleTranslator()
        self._glossaries = glossaries or GlossaryStore()
        self._rebuilder = rebuilder or SubtitleRebuilder()
        self._player = player or SystemClipPlayer()
        self.speakers_panel: SpeakersPanel | None = None
        self._now = clock
        self._last_update_check: datetime | None = None
        self._ignored_version: str | None = None
        self._update: UpdateCheck | None = None  # a versão nova mostrada na faixa
        self._persist = persist
        self._video: Path | None = None
        self._media: MediaInfo | None = None
        self._fixed_dir: Path | None = None  # lembrada mesmo com "Mesma pasta do vídeo"
        self._last_open_dir: Path | None = None
        self._outputs = OutputSelection()  # última seleção válida (para salvar)
        self._start_maximized = False
        self._applying = False  # aplicando preferências: mudanças não agendam gravação
        self._result: JobResult | None = None
        self._close_when_idle = False
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(config.PREFERENCES_SAVE_DELAY_MS)
        self._save_timer.timeout.connect(self.save_now)
        self._elapsed = QElapsedTimer()
        self._clock = QTimer(self)
        self._clock.setInterval(1000)
        self._clock.timeout.connect(self._update_elapsed)
        self.setWindowTitle(config.APP_NAME)
        self.setMinimumSize(*MINIMUM_SIZE)
        self.resize(*INITIAL_SIZE)
        self._build()
        self._connect()
        preferences = load_preferences()
        self.apply_options(preferences)
        self.restore_geometry(preferences.window_geometry)

    # --- Montagem ----------------------------------------------------------------------

    def _build(self) -> None:
        page = QWidget()
        page.setObjectName("page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 22, 28, 28)
        layout.setSpacing(18)
        self.update_banner = UpdateBanner()
        layout.addWidget(self.update_banner)
        layout.addWidget(self._build_header())
        self.columns = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.columns.setSpacing(18)
        left = QVBoxLayout()
        left.setSpacing(18)
        left.addWidget(self._build_video_card())
        left.addWidget(self._build_subtitle_card())
        left.addStretch()
        right = QVBoxLayout()
        right.setSpacing(14)
        right.addWidget(self._build_output_card())
        right.addWidget(self._build_process_button())
        right.addWidget(self.validation_hint)
        right.addWidget(self._build_progress_card())
        right.addWidget(self._build_result_card())
        right.addWidget(self._build_speakers_card())
        right.addStretch()
        self.columns.addLayout(left, 1)
        self.columns.addLayout(right, 1)
        layout.addLayout(self.columns)
        scroll = QScrollArea()
        scroll.setObjectName("scroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(page)
        self.setCentralWidget(scroll)

    def _build_header(self) -> QWidget:
        header = QWidget()
        row = QHBoxLayout(header)
        row.setContentsMargins(0, 0, 0, 0)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        title = QLabel(config.APP_NAME)
        title.setObjectName("appTitle")
        subtitle = QLabel(SUBTITLE)
        subtitle.setObjectName("appSubtitle")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        row.addLayout(titles, 1)
        row.addWidget(self._build_settings_button(), 0, Qt.AlignmentFlag.AlignTop)
        return header

    def _build_settings_button(self) -> QPushButton:
        self.settings_button = QPushButton("Configurações")
        self.settings_button.setObjectName("settings")
        menu = QMenu(self.settings_button)
        self.translate_action = menu.addAction("Traduzir legenda existente…")
        self.open_job_action = menu.addAction("Abrir trabalho anterior…")
        menu.addSeparator()
        self.restore_defaults_action = menu.addAction("Restaurar configurações padrão")
        self.models_action = menu.addAction("Modelos…")
        self.open_logs_action = menu.addAction("Abrir pasta de logs")
        self.open_logs_action.setEnabled(self._log_path is not None)
        menu.addSeparator()
        self.check_updates_action = menu.addAction("Verificar atualizações agora")
        self.auto_updates_action = menu.addAction("Verificar atualizações automaticamente")
        self.auto_updates_action.setCheckable(True)
        self.auto_updates_action.setChecked(True)
        menu.addSeparator()
        self.about_action = menu.addAction("Sobre")
        self.settings_button.setMenu(menu)
        return self.settings_button

    def _build_video_card(self) -> Card:
        card = Card("Vídeo", "1")
        self.drop_area = DropArea()
        self.choose_button = QPushButton("Escolher arquivo")
        self.video_name = QLabel()
        self.video_name.setObjectName("videoName")
        self.video_name.setWordWrap(True)
        self.video_info = secondary_label()
        self.track_combo = QComboBox()
        self.video_details = QWidget()
        details = QFormLayout(self.video_details)
        details.setContentsMargins(0, 4, 0, 0)
        details.addRow(self.video_name)
        details.addRow(self.video_info)
        details.addRow("Faixa de áudio a processar", self.track_combo)
        self.video_details.setVisible(False)
        card.add(self.drop_area)
        card.add(self.choose_button)
        card.add(self.video_details)
        return card

    def _build_subtitle_card(self) -> Card:
        card = Card("Legenda", "2")
        form = QFormLayout()
        form.setVerticalSpacing(12)
        self.language_combo = QComboBox()
        self.language_combo.addItem("Detectar automaticamente", None)
        for code, name in config.SPOKEN_LANGUAGES.items():
            self.language_combo.addItem(name, code)
        self.translate_combo = QComboBox()
        self.translate_combo.addItem("Não traduzir", None)
        for code, name in config.SPOKEN_LANGUAGES.items():
            self.translate_combo.addItem(name, code)
        self.natural = NaturalTranslationChoice()
        translate_box = QVBoxLayout()
        translate_box.setSpacing(4)
        translate_box.addWidget(self.translate_combo)
        translate_box.addWidget(self.natural)
        self.glossary_combo = GlossaryCombo()
        self.glossary_combo.setToolTip("Nomes e termos do jogo, para a fala e para a tradução")
        self.edit_glossaries_button = QPushButton("Editar glossários…")
        glossary_row = QHBoxLayout()
        glossary_row.setSpacing(8)
        glossary_row.addWidget(self.glossary_combo, 1)
        glossary_row.addWidget(self.edit_glossaries_button)
        self.precision = SegmentedChoice(PRECISION_OPTIONS)
        self.precision.set_value(Precision.BALANCED)
        precision_box = QVBoxLayout()
        precision_box.setSpacing(4)
        precision_box.addWidget(self.precision)
        precision_box.addWidget(secondary_label("Mais precisão = processamento mais lento"))
        self.max_chars = QSpinBox()
        self.max_chars.setRange(*config.GUI_MAX_CHARS_RANGE)
        self.max_chars.setValue(ScreenState().max_chars)
        self.max_chars.setToolTip(config.SUBTITLE_LANGUAGE_LIMITS_HINT)
        self.max_lines = QSpinBox()
        self.max_lines.setRange(*config.GUI_MAX_LINES_RANGE)
        self.max_lines.setValue(ScreenState().max_lines)
        self.speakers_check = QCheckBox("Separar falas por pessoa")
        self.speakers_hint = secondary_label(SPEAKERS_HINT)
        speakers_box = QVBoxLayout()
        speakers_box.setSpacing(4)
        speakers_box.addWidget(self.speakers_check)
        speakers_box.addWidget(self.speakers_hint)
        form.addRow("Idioma da fala", self.language_combo)
        form.addRow("Traduzir legenda para", translate_box)
        form.addRow("Glossário", glossary_row)
        form.addRow("Precisão da transcrição", precision_box)
        form.addRow("Falantes", speakers_box)
        form.addRow("Máx. de caracteres por linha", self.max_chars)
        form.addRow("Linhas por bloco", self.max_lines)
        card.add(form)
        return card

    def _build_output_card(self) -> Card:
        card = Card("Saída", "3")
        checks = QHBoxLayout()
        self.voice_check = QCheckBox(config.OUTPUT_VOICE)
        self.background_check = QCheckBox(config.OUTPUT_BACKGROUND)
        self.subtitles_check = QCheckBox(config.OUTPUT_SUBTITLES)
        for check in (self.voice_check, self.background_check, self.subtitles_check):
            check.setChecked(True)
            checks.addWidget(check)
        checks.addStretch()
        card.add(checks)
        card.add(QLabel("Pasta de saída"))
        self.video_folder_radio = QRadioButton("Mesma pasta do vídeo")
        self.fixed_folder_radio = QRadioButton("Pasta fixa")
        self.output_mode_group = QButtonGroup(self)
        self.output_mode_group.addButton(self.video_folder_radio)
        self.output_mode_group.addButton(self.fixed_folder_radio)
        self.video_folder_radio.setChecked(True)
        self.change_dir_button = QPushButton("Alterar")
        fixed_row = QHBoxLayout()
        fixed_row.addWidget(self.fixed_folder_radio)
        fixed_row.addStretch()
        fixed_row.addWidget(self.change_dir_button)
        self.output_dir_label = secondary_label()
        self.output_warning = QLabel()
        self.output_warning.setProperty("role", "warning")
        self.output_warning.setWordWrap(True)
        self.output_warning.setVisible(False)
        card.add(self.video_folder_radio)
        card.add(fixed_row)
        card.add(self.output_dir_label)
        card.add(self.output_warning)
        card.add(QLabel("Processar com"))
        devices = QHBoxLayout()
        self.device_group = QButtonGroup(self)
        self.device_buttons: dict[Device, QRadioButton] = {}
        for device, label in (
            (Device.AUTO, "Automático"),
            (Device.CUDA, "GPU"),
            (Device.CPU, "CPU"),
        ):
            button = QRadioButton(label)
            self.device_group.addButton(button)
            self.device_buttons[device] = button
            devices.addWidget(button)
        devices.addStretch()
        self.device_buttons[Device.AUTO].setChecked(True)
        card.add(devices)
        self.device_reason = secondary_label(CHECKING_GPU)
        card.add(self.device_reason)
        return card

    def _build_process_button(self) -> QPushButton:
        self.process_button = QPushButton("Processar")
        self.process_button.setObjectName("primary")
        self.process_button.setMinimumHeight(48)
        self.process_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.validation_hint = secondary_label()
        return self.process_button

    def _build_progress_card(self) -> Card:
        card = Card("Progresso")
        self.step_list = StepList(DISPLAYED_STEPS)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, PROGRESS_STEPS)
        self.progress_bar.setTextVisible(False)
        self.step_message = QLabel()
        self.step_message.setWordWrap(True)
        self.elapsed_label = secondary_label("0:00")
        self.cancel_button = QPushButton("Cancelar")
        self.cancel_button.setEnabled(False)
        status = QHBoxLayout()
        status.addWidget(self.step_message, 1)
        status.addWidget(self.elapsed_label)
        card.add(self.step_list)
        card.add(self.progress_bar)
        card.add(status)
        card.add(self.cancel_button)
        return card

    def _build_result_card(self) -> Card:
        self.result_card = Card("Concluído")
        self.result_card.setProperty("role", "done")
        self.result_grid = QFormLayout()
        self.result_folder = QLabel()
        self.result_folder.setWordWrap(True)
        self.result_files = QLabel()
        self.result_language = QLabel()
        self.result_device = QLabel()
        self.result_time = QLabel()
        self.result_grid.addRow("Pasta", self.result_folder)
        self.result_grid.addRow("Arquivos", self.result_files)
        self.result_grid.addRow("Idioma", self.result_language)
        self.result_names = QLabel()
        self.result_grid.addRow("Glossário", self.result_names)
        self.result_grid.addRow("Dispositivo", self.result_device)
        self.result_grid.addRow("Tempo", self.result_time)
        self.warnings_label = QLabel()
        self.warnings_label.setProperty("role", "warning")
        self.warnings_label.setWordWrap(True)
        self.open_folder_button = QPushButton("Abrir pasta")
        self.result_card.add(self.result_grid)
        self.result_card.add(self.warnings_label)
        self.result_card.add(self.open_folder_button)
        self.result_card.setVisible(False)
        return self.result_card

    def _build_speakers_card(self) -> Card:
        self.speakers_card = Card("Falantes")
        self.speakers_message = secondary_label()
        self.speakers_message.setVisible(False)
        self.speakers_card.add(self.speakers_message)
        self.speakers_card.setVisible(False)
        return self.speakers_card

    def _connect(self) -> None:
        self.choose_button.clicked.connect(self._choose_video)
        self.drop_area.file_dropped.connect(self.set_video)
        self.change_dir_button.clicked.connect(self._choose_output_dir)
        self.edit_glossaries_button.clicked.connect(self._edit_glossaries)
        self.video_folder_radio.clicked.connect(self._use_video_folder)
        self.fixed_folder_radio.clicked.connect(self._use_fixed_folder)
        self.restore_defaults_action.triggered.connect(self._restore_defaults)
        self.models_action.triggered.connect(self._show_models)
        self.translate_action.triggered.connect(self._show_translate)
        self.open_job_action.triggered.connect(self._open_job)
        self.open_logs_action.triggered.connect(self._open_logs)
        self.about_action.triggered.connect(self._show_about)
        self.check_updates_action.triggered.connect(self._check_updates_now)
        self.auto_updates_action.toggled.connect(self.schedule_save)
        self.update_banner.notes_requested.connect(self._show_release_notes)
        self.update_banner.download_requested.connect(self._download_update)
        self.update_banner.ignore_requested.connect(self._ignore_update)
        self.process_button.clicked.connect(self._process)
        self.cancel_button.clicked.connect(self._cancel)
        self.open_folder_button.clicked.connect(self._open_folder)
        for check in (self.voice_check, self.background_check, self.subtitles_check):
            check.toggled.connect(self._reset_progress)
        self.translate_combo.currentIndexChanged.connect(self._reset_progress)
        self.speakers_check.toggled.connect(self._reset_progress)
        self.precision.changed.connect(self.refresh)
        self.device_group.buttonToggled.connect(self.refresh)
        self._connect_preference_changes()
        controller = self._controller
        controller.hardware_ready.connect(self.refresh)
        controller.media_ready.connect(self._on_media_ready)
        controller.media_failed.connect(self._on_media_failed)
        controller.job_started.connect(self._on_job_started)
        controller.progressed.connect(self._on_progress)
        controller.succeeded.connect(self._on_succeeded)
        controller.failed.connect(self._on_failed)
        controller.cancelled.connect(self._on_cancelled)
        controller.busy_changed.connect(self._on_busy_changed)
        controller.update_checked.connect(self._on_update_checked)

    def _connect_preference_changes(self) -> None:
        """Qualquer opção alterada agenda a gravação das preferências."""
        for check in (self.voice_check, self.background_check, self.subtitles_check):
            check.toggled.connect(self._remember_outputs)
            check.toggled.connect(self.schedule_save)
        self.language_combo.currentIndexChanged.connect(self.schedule_save)
        self.translate_combo.currentIndexChanged.connect(self.schedule_save)
        self.natural.changed.connect(self.schedule_save)
        self.glossary_combo.currentIndexChanged.connect(self.schedule_save)
        self.speakers_check.toggled.connect(self.schedule_save)
        self.precision.changed.connect(self.schedule_save)
        self.max_chars.valueChanged.connect(self.schedule_save)
        self.max_lines.valueChanged.connect(self.schedule_save)
        self.device_group.buttonToggled.connect(self.schedule_save)
        self.output_mode_group.buttonToggled.connect(self.schedule_save)

    # --- Estado da tela ----------------------------------------------------------------

    def current_state(self) -> ScreenState:
        precision = self.precision.value()
        assert isinstance(precision, Precision)
        return ScreenState(
            video=self._video,
            track=self.track_combo.currentData(),
            language=self.language_combo.currentData(),
            target_language=self.translate_combo.currentData(),
            translation_quality=self.natural.quality(),
            glossary=self.glossary_combo.glossary(),
            split_speakers=self.speakers_check.isChecked(),
            precision=precision,
            max_chars=self.max_chars.value(),
            max_lines=self.max_lines.value(),
            voice=self.voice_check.isChecked(),
            background=self.background_check.isChecked(),
            subtitles=self.subtitles_check.isChecked(),
            output_dir=self._fixed_dir if self.output_mode() is OutputMode.FIXED_FOLDER else None,
            device=self.selected_device(),
        )

    def output_mode(self) -> OutputMode:
        if self.fixed_folder_radio.isChecked():
            return OutputMode.FIXED_FOLDER
        return OutputMode.VIDEO_FOLDER

    def selected_device(self) -> Device:
        for device, button in self.device_buttons.items():
            if button.isChecked():
                return device
        return Device.AUTO

    def refresh(self) -> None:
        """Atualiza o que depende das escolhas: botão, dica, etapas, pasta e dispositivo."""
        state = self.current_state()
        busy = self._controller.busy
        problem = validation_problem(state)
        loading = self._video is not None and self._media is None
        self.process_button.setEnabled(not busy and problem is None and not loading)
        self.process_button.setText("Processando…" if busy else "Processar")
        hint = "Lendo o vídeo…" if loading and problem is None else problem or ""
        self.validation_hint.setText("" if busy else hint)
        self.validation_hint.setVisible(bool(self.validation_hint.text()))
        self._refresh_output_dir()
        self._refresh_device()
        self._refresh_translation()

    def _reset_progress(self) -> None:
        """Volta o cartão de progresso ao início, com as etapas das saídas marcadas."""
        self.step_list.reset(steps_to_run(self.current_state()))
        self.progress_bar.setValue(0)
        self.step_message.setText(
            "Aguardando um vídeo." if self._video is None else "Pronto para processar."
        )
        self.refresh()

    def _refresh_output_dir(self) -> None:
        folder = self.current_state().output_dir
        if folder is not None:
            self.output_dir_label.setText(wrappable_path(folder))
        elif self._video is not None:
            self.output_dir_label.setText(f"{wrappable_path(self._video.parent)} (pasta do vídeo)")
        else:
            self.output_dir_label.setText("A pasta de cada vídeo")

    def _refresh_device(self) -> None:
        state = self.current_state()
        decision = self._controller.device_decision(state.device, state.precision)
        if decision is None:
            self.device_reason.setText(CHECKING_GPU)
        else:
            self.device_reason.setText(f"{DEVICE_LABELS[decision.device]}: {decision.reason}")

    def _refresh_translation(self) -> None:
        """As opções do texto precisam da legenda; a tradução natural, também de GPU com VRAM."""
        enabled = self.subtitles_check.isChecked() and not self._controller.busy
        self.translate_combo.setEnabled(enabled)
        self.glossary_combo.setEnabled(enabled)
        self.speakers_check.setEnabled(enabled)
        checking = self._controller.hardware is None
        problem = self._controller.natural_translation_problem(self.selected_device())
        self.natural.set_availability(enabled, CHECKING_GPU if checking else problem, checking)

    def _set_inputs_enabled(self, enabled: bool) -> None:
        for widget in (
            self.drop_area, self.choose_button, self.track_combo, self.language_combo,
            self.precision, self.max_chars, self.max_lines, self.voice_check,
            self.background_check, self.subtitles_check, self.change_dir_button,
            self.video_folder_radio, self.fixed_folder_radio, *self.device_buttons.values(),
        ):  # fmt: skip
            widget.setEnabled(enabled)
        self.restore_defaults_action.setEnabled(enabled)
        self.models_action.setEnabled(enabled)  # o trabalho está usando os modelos
        self.translate_action.setEnabled(enabled)
        self.open_job_action.setEnabled(enabled)
        if enabled:
            self._refresh_track_combo_enabled()

    def _refresh_track_combo_enabled(self) -> None:
        self.track_combo.setEnabled(self.track_combo.count() > 1)

    # --- Vídeo e pasta -----------------------------------------------------------------

    def _choose_video(self) -> None:
        path = self._dialogs.choose_video(self, existing_dir(self._last_open_dir))
        if path is not None:
            self._last_open_dir = path.parent
            self.schedule_save()
            self.set_video(path)

    def set_video(self, path: Path) -> None:
        """Escolhe o vídeo e começa a ler as faixas em segundo plano."""
        self._video = path
        self._media = None
        self._result = None
        self.result_card.setVisible(False)
        self._clear_speakers()
        self.video_name.setText(path.name)
        self.video_info.setText("Lendo o vídeo…")
        self.track_combo.clear()
        self.track_combo.setEnabled(False)
        self.video_details.setVisible(True)
        self._controller.load_video(path)
        self._reset_progress()

    def _on_media_ready(self, path: object, info: object) -> None:
        assert isinstance(info, MediaInfo)
        self._media = info
        count = len(info.audio_tracks)
        tracks = "1 faixa de áudio" if count == 1 else f"{count} faixas de áudio"
        self.video_info.setText(f"Duração {format_clock(info.duration)} · {tracks}")
        self.track_combo.clear()
        options = track_options(info)
        for label, value in options:
            self.track_combo.addItem(label, value)
        self.track_combo.setCurrentIndex(len(options) - 1)  # "Todas misturadas" (ou a única)
        self._refresh_track_combo_enabled()
        self.refresh()

    def _on_media_failed(self, path: object, error: object) -> None:
        assert isinstance(error, SeparadorError)
        self._video = None
        self._media = None
        self.video_details.setVisible(False)
        self._reset_progress()
        self._dialogs.show_error(self, error, self._log_path)

    def _choose_output_dir(self) -> bool:
        """Escolhe a pasta fixa (e passa a usá-la); False se o usuário desistir."""
        start = self._fixed_dir or (self._video.parent if self._video else None)
        folder = self._dialogs.choose_folder(self, start)
        if folder is None:
            return False
        self._fixed_dir = folder
        self.fixed_folder_radio.setChecked(True)
        self._show_output_warning("")
        self.schedule_save()
        self.refresh()
        return True

    def _use_video_folder(self) -> None:
        self._show_output_warning("")
        self.refresh()

    def _use_fixed_folder(self) -> None:
        """Usa a pasta fixa lembrada; sem ela (ou se sumiu), pede uma."""
        self._show_output_warning("")
        if existing_dir(self._fixed_dir) is None and not self._choose_output_dir():
            self.video_folder_radio.setChecked(True)
        self.refresh()

    def _show_output_warning(self, text: str) -> None:
        self.output_warning.setText(text)
        self.output_warning.setVisible(bool(text))

    # --- Processamento -----------------------------------------------------------------

    def _process(self) -> None:
        try:
            self._controller.start(self.current_state())
        except SeparadorError as error:
            self._dialogs.show_error(self, error, self._log_path)

    def _cancel(self) -> None:
        self.cancel_button.setEnabled(False)
        self.step_message.setText("Cancelando… aguardando a limpeza dos arquivos temporários.")
        self._controller.cancel()

    def _on_job_started(self, steps: object) -> None:
        assert isinstance(steps, tuple)
        self.step_list.reset(steps)
        self.progress_bar.setValue(0)
        self.step_message.setText("Preparando…")
        self.result_card.setVisible(False)
        self._clear_speakers()
        self._elapsed.start()
        self._update_elapsed()
        self._clock.start()

    def _on_progress(self, event: object) -> None:
        assert isinstance(event, ProgressEvent)
        self.progress_bar.setValue(round(event.overall * PROGRESS_STEPS))
        self.step_message.setText(event.message)
        self.step_list.advance_to(event.step)

    def _on_succeeded(self, result: object) -> None:
        assert isinstance(result, JobResult)
        self._result = result
        self.step_list.finish()
        self.progress_bar.setValue(PROGRESS_STEPS)
        self.step_message.setText("Concluído.")
        self._show_result(result)

    def _on_failed(self, error: object) -> None:
        assert isinstance(error, SeparadorError)
        self.step_list.interrupt()
        self.step_message.setText("O processamento falhou.")
        self._dialogs.show_error(self, error, self._log_path)

    def _on_cancelled(self) -> None:
        self.step_list.interrupt()
        self.step_message.setText("Cancelado.")

    def _on_busy_changed(self, busy: bool) -> None:
        self.cancel_button.setEnabled(busy)
        self._set_inputs_enabled(not busy)
        if not busy:
            self._clock.stop()
            self._update_elapsed()
            if self._close_when_idle:
                self.close()
                return
        self.refresh()

    def _update_elapsed(self) -> None:
        if self._elapsed.isValid():
            self.elapsed_label.setText(format_clock(self._elapsed.elapsed() / 1000))

    def _show_result(self, result: JobResult) -> None:
        self.result_folder.setText(wrappable_path(result.output_folder))
        self.result_files.setText(", ".join(path.name for path in result.files))
        self.result_language.setText(result.detected_language or "—")
        corrected = result.names_corrected
        self.result_names.setText("" if corrected is None else format_corrections(corrected))
        self.result_grid.setRowVisible(self.result_names, corrected is not None)
        self.result_device.setText(DEVICE_LABELS.get(result.device_used, str(result.device_used)))
        self.result_time.setText(format_seconds(result.elapsed_seconds))
        warnings = "\n".join(f"Aviso: {warning}" for warning in result.warnings)
        self.warnings_label.setText(warnings)
        self.warnings_label.setVisible(bool(warnings))
        set_style_property(self.result_card, "role", "done")
        self.result_card.setVisible(True)
        self._show_speakers(result)

    # --- Falantes ------------------------------------------------------------------------

    def _show_speakers(self, result: JobResult) -> None:
        """O painel de falantes, se o vídeo foi processado separando as falas por pessoa."""
        if not result.speakers:
            return
        self.speakers_card.setVisible(True)
        if result.saved_job_path is None:
            self._show_speakers_message("O trabalho não foi guardado: veja o aviso acima.")
            return
        try:
            job = load_job(result.output_folder)
        except SeparadorError as error:
            self._show_speakers_message(error.user_message)
            return
        self.speakers_panel = SpeakersPanel(
            result.output_folder, job, self._rebuilder, self._player, self._show_panel_error
        )
        self.speakers_card.add(self.speakers_panel)

    def _show_speakers_message(self, text: str) -> None:
        self.speakers_message.setText(text)
        self.speakers_message.setVisible(True)

    def _show_panel_error(self, parent: QWidget, error: SeparadorError) -> None:
        self._dialogs.show_error(parent, error, self._log_path)

    def _clear_speakers(self) -> None:
        if self.speakers_panel is not None:
            self.speakers_panel.shutdown()
            self.speakers_panel.deleteLater()
            self.speakers_panel = None
        self.speakers_message.setVisible(False)
        self.speakers_card.setVisible(False)

    def _open_job(self) -> None:
        """Abre o painel de falantes de uma pasta de saída já processada."""
        start = self._result.output_folder if self._result else existing_dir(self._last_open_dir)
        folder = self._dialogs.choose_job_folder(self, start)
        if folder is None:
            return
        try:
            output_folder = output_folder_of(folder)
            job = load_job(output_folder)
        except SeparadorError as error:
            self._dialogs.show_error(self, error, self._log_path)
            return
        self._dialogs.show_speakers(
            self, output_folder, job, self._rebuilder, self._player, self._log_path
        )

    def _open_folder(self) -> None:
        if self._result is not None:
            self._dialogs.open_folder(self._result.output_folder)

    # --- Preferências ---------------------------------------------------------------------

    def apply_options(self, prefs: UserPreferences) -> None:
        """Mostra as opções salvas na tela (sem agendar uma nova gravação)."""
        self._applying = True
        try:
            self.precision.set_value(prefs.precision)
            self.device_buttons[prefs.device].setChecked(True)
            language = self.language_combo.findData(prefs.source_language)
            self.language_combo.setCurrentIndex(0 if prefs.source_language is None else language)
            target = self.translate_combo.findData(prefs.target_language)
            self.translate_combo.setCurrentIndex(0 if prefs.target_language is None else target)
            self._load_glossaries(prefs.glossary)
            self.speakers_check.setChecked(prefs.split_speakers)
            self.natural.set_wanted(prefs.translation_quality is TranslationQuality.NATURAL)
            self.voice_check.setChecked(prefs.outputs.voice)
            self.background_check.setChecked(prefs.outputs.background)
            self.subtitles_check.setChecked(prefs.outputs.subtitles)
            self.max_chars.setValue(prefs.max_chars_per_line)
            self.max_lines.setValue(prefs.max_lines)
            self._outputs = prefs.outputs
            self._last_open_dir = prefs.last_open_dir
            self._fixed_dir = prefs.fixed_output_dir
            self._apply_output_mode(prefs.output_mode)
            self.auto_updates_action.setChecked(prefs.check_updates)
            self._last_update_check = prefs.last_update_check
            self._ignored_version = prefs.ignored_version
        finally:
            self._applying = False
        self._reset_progress()

    def _apply_output_mode(self, mode: OutputMode) -> None:
        """Pasta fixa salva que não existe mais volta para a pasta do vídeo, com aviso."""
        fixed = self._fixed_dir
        missing = mode is OutputMode.FIXED_FOLDER and (fixed is None or not fixed.is_dir())
        use_fixed = mode is OutputMode.FIXED_FOLDER and not missing
        (self.fixed_folder_radio if use_fixed else self.video_folder_radio).setChecked(True)
        warning = f"A pasta fixa “{fixed}” não existe mais. Usando a mesma pasta do vídeo."
        self._show_output_warning(warning if missing else "")

    def current_preferences(self) -> UserPreferences:
        """Preferências com o que está na tela agora (vídeo e faixa ficam de fora)."""
        state = self.current_state()
        glossary = state.glossary
        return UserPreferences(
            precision=state.precision,
            device=state.device,
            source_language=state.language,
            target_language=state.target_language,
            translation_quality=self.natural.wanted_quality(),
            glossary=glossary.name if glossary is not None else None,
            split_speakers=state.split_speakers,
            outputs=self._outputs,
            max_chars_per_line=state.max_chars,
            max_lines=state.max_lines,
            output_mode=self.output_mode(),
            fixed_output_dir=self._fixed_dir,
            last_open_dir=self._last_open_dir,
            window_geometry=encode_geometry(self.current_geometry()),
            check_updates=self.auto_updates_action.isChecked(),
            last_update_check=self._last_update_check,
            ignored_version=self._ignored_version,
        )

    def _remember_outputs(self) -> None:
        """Guarda a seleção de saídas, se válida: com nenhuma marcada, salva a última."""
        state = self.current_state()
        if state.voice or state.background or state.subtitles:
            self._outputs = OutputSelection(state.voice, state.background, state.subtitles)

    def schedule_save(self) -> None:
        """Grava depois de um instante sem mudanças (não a cada clique)."""
        if not self._applying:
            self._save_timer.start()

    def save_now(self) -> None:
        self._save_timer.stop()
        if not self._persist:
            return
        try:
            save_preferences(self.current_preferences())
        except PreferencesError as error:
            logger.warning("%s", error)

    def _restore_defaults(self) -> None:
        if self._dialogs.confirm_restore_defaults(self):
            # A data da última verificação e a versão ignorada não são opções: ficam.
            self.apply_options(
                UserPreferences(
                    last_update_check=self._last_update_check,
                    ignored_version=self._ignored_version,
                )
            )
            self.save_now()

    def _show_about(self) -> None:
        notices = config.third_party_notices_path()
        self._dialogs.show_about(self, notices if notices.is_file() else None)

    def _show_models(self) -> None:
        speakers = self.speakers_check.isChecked()
        self._dialogs.show_models(self, self._models, self._log_path, speakers)

    def _load_glossaries(self, selected: str | None) -> None:
        self.glossary_combo.set_glossaries(self._glossaries.load_all(), selected)

    def _edit_glossaries(self) -> None:
        glossary = self.glossary_combo.glossary()
        active = glossary.name if glossary is not None else None
        self._load_glossaries(
            self._dialogs.edit_glossaries(self, self._glossaries, active, self._log_path)
        )

    def _show_translate(self) -> None:
        state = self.current_state()
        options = TranslateOptions(
            target_language=state.target_language,
            natural=self.natural.wanted_quality() is TranslationQuality.NATURAL,
            natural_problem=self._controller.natural_translation_problem(state.device),
            device=state.device,
            rules=SubtitleRules(max_chars_per_line=state.max_chars, max_lines=state.max_lines),
            start_dir=existing_dir(self._last_open_dir),
            glossaries=tuple(self._glossaries.load_all()),
            glossary=state.glossary.name if state.glossary is not None else None,
        )
        self._dialogs.show_translate(self, self._subtitle_translator, options, self._log_path)

    # --- Versão nova ---------------------------------------------------------------------

    def start_update_check(self) -> None:
        """Ao abrir: verifica em segundo plano, se ligado e se a última foi há mais de 24 h."""
        if self.auto_updates_action.isChecked() and is_check_due(
            self._last_update_check, self._now()
        ):
            self._controller.check_updates(manual=False)

    def _check_updates_now(self) -> None:
        self._controller.check_updates(manual=True)

    def _on_update_checked(self, result: object, manual: bool) -> None:
        assert isinstance(result, UpdateCheck)
        if result.status is not UpdateStatus.FAILED:
            self._last_update_check = self._now()
            self.schedule_save()
        newer = result.status is UpdateStatus.NEWER and result.version is not None
        if newer and (manual or result.version != self._ignored_version):
            self._update = result
            self.update_banner.show_version(result.version or "")
        if manual:
            self._dialogs.show_update_result(self, result)

    def _show_release_notes(self) -> None:
        update = self._update
        if update is not None and self._dialogs.show_release_notes(
            self, update.version or "", update.notes
        ):
            self._download_update()

    def _download_update(self) -> None:
        if self._update is not None and self._update.url is not None:
            self._dialogs.open_url(self._update.url)

    def _ignore_update(self) -> None:
        if self._update is not None:
            self._ignored_version = self._update.version
            self.schedule_save()
        self.update_banner.hide()

    def _open_logs(self) -> None:
        if self._log_path is not None:
            self._dialogs.open_folder(self._log_path.parent)

    # --- Tamanho e posição ------------------------------------------------------------

    def current_geometry(self) -> WindowGeometry:
        maximized = self.isMaximized()
        rect = self.normalGeometry() if maximized else self.geometry()
        return WindowGeometry(rect, maximized)

    def restore_geometry(self, text: str | None) -> None:
        """Volta ao tamanho e à posição salvos, ajustados às telas de agora."""
        geometry = decode_geometry(text)
        if geometry is None:
            return
        screens = [screen.availableGeometry() for screen in QGuiApplication.screens()]
        primary = QGuiApplication.primaryScreen().availableGeometry()
        rect = fit_on_screens(geometry.rect, screens, primary, QSize(*MINIMUM_SIZE))
        self.setGeometry(rect)
        self._start_maximized = geometry.maximized

    def show_window(self) -> None:
        """Mostra a janela (maximizada, se estava assim ao fechar)."""
        if self._start_maximized:
            self.showMaximized()
        else:
            self.show()

    # --- Janela ------------------------------------------------------------------------

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - nome definido pelo Qt
        """Em janela estreita, as colunas ficam uma sobre a outra."""
        narrow = event.size().width() < STACK_BELOW_WIDTH
        direction = QBoxLayout.Direction.TopToBottom if narrow else QBoxLayout.Direction.LeftToRight
        if self.columns.direction() != direction:
            self.columns.setDirection(direction)
        super().resizeEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - nome definido pelo Qt
        """Durante o processamento, confirma, cancela, espera a limpeza e só então fecha."""
        if self._controller.busy:
            event.ignore()
            if not self._close_when_idle and self._dialogs.confirm_close(self):
                self._close_when_idle = True
                self._cancel()
            return
        self._controller.shutdown()
        if self.speakers_panel is not None:
            self.speakers_panel.shutdown()
        self.save_now()
        event.accept()
