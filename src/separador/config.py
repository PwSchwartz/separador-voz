"""Configurações e constantes do aplicativo (única fonte do nome e da versão)."""

import os
import sys
from pathlib import Path
from typing import Final

from separador.models import (
    Device,
    ModelFile,
    ModelPin,
    Precision,
    StepName,
    TranslationQuality,
)

APP_NAME: Final[str] = "Separador de Voz e Legendas"
# Única fonte da versão: instalador, executáveis, janela e "Sobre" leem daqui (o
# pyproject.toml repete o valor, conferido por tests/test_config.py).
APP_VERSION: Final[str] = "3.4.0"
APP_DESCRIPTION: Final[str] = "Separa a voz do fundo em gravações de jogos e gera legendas .srt"
# Licença do app (SPDX, a mesma do pyproject.toml). É GPL porque o PyAV, usado pelo
# faster-whisper, traz o libx264 e o libx265 (GPL); ver packaging/LICENCAS-TERCEIROS.txt.
APP_LICENSE: Final[str] = "GPL-3.0-or-later"
APP_LICENSE_NAME: Final[str] = "GNU GPL versão 3 ou posterior"
# Repositório público: oferta do código-fonte exigida pela GPL ("Sobre",
# LICENCAS-TERCEIROS.txt) e página de downloads (Releases).
REPOSITORY_URL: Final[str] = "https://github.com/PwSchwartz/separador-voz"
RELEASES_URL: Final[str] = f"{REPOSITORY_URL}/releases"
# Aviso de versão nova: a última Release publicada, pela API pública do GitHub (sem login; ela
# já deixa de fora rascunhos e pré-versões). Nada é baixado nem enviado além do pedido em si.
UPDATE_API_URL: Final[str] = (
    REPOSITORY_URL.replace("https://github.com/", "https://api.github.com/repos/")
    + "/releases/latest"
)
UPDATE_TIMEOUT_SECONDS: Final[float] = 5.0
# Na interface, a verificação automática acontece no máximo uma vez neste intervalo.
UPDATE_CHECK_INTERVAL_HOURS: Final[float] = 24.0
# Identificação no pedido: só o nome e a versão do aplicativo (sem espaços, como pede o HTTP).
UPDATE_USER_AGENT: Final[str] = f"{APP_NAME.replace(' ', '')}/{APP_VERSION} (+{REPOSITORY_URL})"
# Na pasta do app empacotado, ao lado dos executáveis (copiados pelo packaging/licencas.py).
APP_LICENSE_FILENAME: Final[str] = "LICENSE.txt"
THIRD_PARTY_NOTICES_FILENAME: Final[str] = "LICENCAS-TERCEIROS.txt"
# AppId do instalador (Inno Setup). NUNCA mude: é por ele que uma versão nova atualiza a
# instalada em vez de instalar outra cópia ao lado.
INSTALLER_APP_ID: Final[str] = "371F36C8-A08D-4A14-B318-DFD8AB27A421"
# Mutex nomeado criado pela interface enquanto está aberta: o instalador (AppMutex) o
# usa para pedir que o app seja fechado antes de atualizar. Sem espaços nem vírgulas.
APP_MUTEX_NAME: Final[str] = APP_NAME.replace(" ", "") + ".Aberto"
# Identidade do app na barra de tarefas do Windows (agrupa as janelas e fixa o ícone).
APP_USER_MODEL_ID: Final[str] = "SeparadorVoz.SeparadorDeVozELegendas"
# Executáveis do app empacotado: a interface gráfica leva o APP_NAME.
CLI_EXECUTABLE_NAME: Final[str] = "separador"
# Argumento oculto da interface: abre, espera a detecção do hardware e fecha (verificação).
GUI_AUTOTEST_FLAG: Final[str] = "--autoteste"
GUI_AUTOTEST_TIMEOUT_SECONDS: Final[float] = 180.0
# Bibliotecas de IA que o autoteste importa: no app empacotado, falta de alguma é defeito
# do pacote (a detecção de hardware nem importa o torch num PC sem GPU NVIDIA).
GUI_AUTOTEST_MODULES: Final[tuple[str, ...]] = ("torch", "faster_whisper", "demucs.htdemucs")

# Áudio
SAMPLE_RATE: Final[int] = 48000  # padrão do Vegas
AUDIO_CHANNELS: Final[int] = 2
AUDIO_CODEC: Final[str] = "pcm_s16le"  # WAV PCM 16 bits
EXTRACTED_AUDIO_FILENAME: Final[str] = "audio.wav"

# FFmpeg
FFMPEG_DIR_ENV_VAR: Final[str] = "SEPARADOR_FFMPEG_DIR"
FFMPEG_BUNDLED_DIRNAME: Final[str] = "ffmpeg"  # pasta ao lado do .exe (v2)
FFMPEG_STDERR_TAIL_LINES: Final[int] = 20

# Modelos de IA
DEMUCS_MODEL: Final[str] = "htdemucs"
WHISPER_MODELS: Final[dict[Precision, str]] = {
    Precision.FAST: "small",
    Precision.BALANCED: "medium",
    Precision.MAX: "large-v3",
}
# Versão exata de cada modelo. O aplicativo só baixa e só carrega estes arquivos: uma
# mudança no Hugging Face Hub não chega ao usuário sem passar por aqui. Para atualizar,
# confira a licença da revisão nova e troque revisão, tamanhos e SHA-256 juntos. Os nomes
# são conferidos com os pacotes demucs e faster-whisper em tests/test_model_catalog.py.
DEMUCS_PIN: Final[ModelPin] = ModelPin(
    "adefossez/HTDemucs",
    "cbc8a9b1a87023b7fd74e7b3412e6321c0eab003",
    (
        ModelFile(
            "htdemucs.yaml",
            21,
            "239c445d0b14454d541ad8bd9bb271c9e536d267e8a4625208744cbb2e7bb66c",
        ),
        ModelFile(
            "955717e8.safetensors",
            84025440,
            "d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd",
        ),
    ),
)
WHISPER_PINS: Final[dict[Precision, ModelPin]] = {
    Precision.FAST: ModelPin(
        "Systran/faster-whisper-small",
        "536b0662742c02347bc0e980a01041f333bce120",
        (
            ModelFile(
                "config.json",
                2370,
                "b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828",
            ),
            ModelFile(
                "tokenizer.json",
                2203239,
                "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
            ),
            ModelFile(
                "vocabulary.txt",
                459861,
                "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
            ),
            ModelFile(
                "model.bin",
                483546902,
                "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671",
            ),
        ),
    ),
    Precision.BALANCED: ModelPin(
        "Systran/faster-whisper-medium",
        "08e178d48790749d25932bbc082711ddcfdfbc4f",
        (
            ModelFile(
                "config.json",
                2257,
                "3622a2ddc41ec0e0fd4e68c13c6830f03b90c38d89aaad184de02c8c642cf807",
            ),
            ModelFile(
                "tokenizer.json",
                2203239,
                "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
            ),
            ModelFile(
                "vocabulary.txt",
                459861,
                "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
            ),
            ModelFile(
                "model.bin",
                1527906378,
                "9b45e1009dcc4ab601eff815b61d80e60ce3fd8c74c1a14f4a282258286b51ae",
            ),
        ),
    ),
    Precision.MAX: ModelPin(
        "Systran/faster-whisper-large-v3",
        "edaa852ec7e145841d8ffdb056a99866b5f0a478",
        (
            ModelFile(
                "config.json",
                2394,
                "a9306624f5ec14270a014b647e5c316b6e03a662c369758d1b90697a7b0655b9",
            ),
            ModelFile(
                "preprocessor_config.json",
                340,
                "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
            ),
            ModelFile(
                "tokenizer.json",
                2480617,
                "6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca",
            ),
            ModelFile(
                "vocabulary.json",
                1068114,
                "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
            ),
            ModelFile(
                "model.bin",
                3087284237,
                "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1",
            ),
        ),
    ),
}
# Tradução: Hy-MT3 em GGUF Q4, dos repositórios oficiais da Tencent (Apache-2.0).
HY_MT_PINS: Final[dict[TranslationQuality, ModelPin]] = {
    TranslationQuality.STANDARD: ModelPin(
        "tencent/Hy-MT3-1.8B-GGUF",
        "02969629feae5b30a9c084179517a5de188f8862",
        (
            ModelFile(
                "Hy-MT3-1.8B-Q4_K_M.gguf",
                1348432160,
                "bae6e591103654ff43ef0de7d1492f6e6df1f955505f6bb2cc52e86fc399a942",
            ),
        ),
    ),
    TranslationQuality.NATURAL: ModelPin(
        "tencent/Hy-MT3-7B-GGUF",
        "4447cb3fa166b0a9b7219fe942a7fa979ac46423",
        (
            ModelFile(
                "Hy-MT3-7B-Q4_K_M.gguf",
                5145531232,
                "e08a5098918c6615e1a84fbe714637237bfdc832e17761bdde4bb65878eb17c9",
            ),
        ),
    ),
}
# Falas por pessoa: os dois modelos rodam juntos, na CPU. A conversão do Nemotron-3-Diarization
# (NVIDIA, OpenMDW-1.1) para ONNX é da onnx-community; a do CAM++ (3D-Speaker, Apache-2.0), do
# autor do sherpa-onnx.
NEMOTRON_PIN: Final[ModelPin] = ModelPin(
    "onnx-community/Nemotron-3-Diarization-ONNX",
    "353b6f8ad2cac3580e982d7fbdf0a010786b0406",
    (
        ModelFile(
            "onnx/model.onnx",
            303466,
            "12a7c98fc1ee6ec98ea728c7ffd9fcf6b245f3c9c1ea9f7c2a7cc47c023e3f9d",
        ),
        # Os pesos; o model.onnx os procura por este nome, na mesma pasta.
        ModelFile(
            "onnx/model.onnx_data",
            398184448,
            "c293d9b5930eb9f6172f095ced052c0d1bbdbeb2594a115497583ca209b1dbd6",
        ),
    ),
)
CAMPPLUS_PIN: Final[ModelPin] = ModelPin(
    "csukuangfj/speaker-embedding-models",
    "7829dca2f727a909e19d85983779c16db91a8f98",
    (
        ModelFile(
            "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
            28281165,
            "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
        ),
    ),
)
HY_MT_MODELS: Final[dict[TranslationQuality, str]] = {
    TranslationQuality.STANDARD: "Hy-MT3 1.8B",
    TranslationQuality.NATURAL: "Hy-MT3 7B",
}
# Verificação de conexão antes de baixar: passado este prazo, vale como "sem internet".
MODEL_CONNECTION_TIMEOUT_SECONDS: Final[float] = 5.0
# Bloco de leitura do download: define a frequência do progresso e do cancelamento.
MODEL_DOWNLOAD_CHUNK_BYTES: Final[int] = 1024 * 1024
# Tentativas seguidas sem receber nada novo antes de desistir, e a espera entre elas.
MODEL_DOWNLOAD_ATTEMPTS: Final[int] = 5
MODEL_DOWNLOAD_RETRY_SECONDS: Final[float] = 2.0
# Pasta, em MODELS_DIR, dos downloads pela metade (continuam dali na próxima vez).
PARTIAL_DOWNLOADS_DIRNAME: Final[str] = "parciais"
MIN_VRAM_GB: Final[dict[Precision, float]] = {
    Precision.FAST: 2.0,
    Precision.BALANCED: 4.0,
    Precision.MAX: 6.0,
}
# VRAM total mínima para traduzir na GPU. O pico medido foi de 2,1 GB no modelo padrão e de
# 6,3 GB no natural; a folga é para o Windows e os outros programas.
TRANSLATION_MIN_VRAM_GB: Final[dict[TranslationQuality, float]] = {
    TranslationQuality.STANDARD: 3.0,
    TranslationQuality.NATURAL: 7.0,
}
NATURAL_TRANSLATION_LABEL: Final[str] = (
    "Tradução natural (mais lenta, exige GPU com ≥ "
    f"{TRANSLATION_MIN_VRAM_GB[TranslationQuality.NATURAL]:.0f} GB)"
)
TRANSLATION_QUALITY_LABELS: Final[dict[TranslationQuality, str]] = {
    TranslationQuality.STANDARD: "padrão",
    TranslationQuality.NATURAL: "natural",
}
PRECISION_LABELS: Final[dict[Precision, str]] = {
    Precision.FAST: "rápida",
    Precision.BALANCED: "equilibrada",
    Precision.MAX: "máxima",
}

# Hardware
NVIDIA_SMI_TIMEOUT_SECONDS: Final[float] = 5.0

# Arquivos de saída
OUTPUT_VOICE: Final[str] = "voz.wav"
OUTPUT_BACKGROUND: Final[str] = "fundo.wav"
OUTPUT_SUBTITLES: Final[str] = "legenda.srt"

# Idiomas da fala oferecidos na interface gráfica (código do Whisper → nome). São também os
# idiomas para os quais a legenda pode ser traduzida.
SPOKEN_LANGUAGES: Final[dict[str, str]] = {
    "pt": "Português",
    "en": "Inglês",
    "es": "Espanhol",
    "ja": "Japonês",
    "fr": "Francês",
    "de": "Alemão",
    "it": "Italiano",
    "ko": "Coreano",
    "zh": "Chinês",
    "ru": "Russo",
}
# Limites dos campos "Máx. de caracteres por linha" e "Linhas por bloco" da interface
# (também valem para os valores lidos do arquivo de preferências).
GUI_MAX_CHARS_RANGE: Final[tuple[int, int]] = (10, 80)
GUI_MAX_LINES_RANGE: Final[tuple[int, int]] = (1, 3)

# Preferências da interface gráfica (a CLI não usa: depende só das opções da linha de comando)
PREFERENCES_FILENAME: Final[str] = "preferencias.json"  # em app_data_dir()
# Arquivo de dados corrompido (preferências ou glossário) vira, por exemplo, preferencias.json.bak
CORRUPTED_BACKUP_SUFFIX: Final[str] = ".bak"
PREFERENCES_ENCODING: Final[str] = "utf-8"
# Leitura aceita BOM (o arquivo pode ter sido editado no Bloco de Notas).
PREFERENCES_READ_ENCODING: Final[str] = "utf-8-sig"
PREFERENCES_SCHEMA_VERSION: Final[int] = 2  # aumente ao mudar o formato (e crie a migração)
# Espera depois da última mudança na tela antes de gravar (evita gravar a cada clique).
PREFERENCES_SAVE_DELAY_MS: Final[int] = 500

# Pipeline
# Motores usados por padrão (nomes do registro em engines/defaults.py).
DEFAULT_SEPARATOR: Final[str] = "demucs"
DEFAULT_TRANSCRIBER: Final[str] = "faster-whisper"
DEFAULT_TRANSLATOR: Final[str] = "hy-mt3"
DEFAULT_DIARIZER: Final[str] = "nemotron"
# Peso de cada etapa no progresso geral. O pipeline normaliza os pesos das etapas que
# vão rodar (sem legenda, por exemplo, transcrever e montar ficam de fora).
STEP_WEIGHTS: Final[dict[StepName, float]] = {
    StepName.EXTRACT_AUDIO: 0.05,
    StepName.SEPARATE: 0.35,
    StepName.TRANSCRIBE: 0.50,
    StepName.DIARIZE: 0.05,
    StepName.BUILD_SUBTITLES: 0.05,
    StepName.TRANSLATE: 0.15,
    StepName.EXPORT: 0.05,
}
# Peso do download por GB a baixar, na escala de STEP_WEIGHTS (o resto do trabalho com
# legenda soma 1): com 2 GB, o download ocupa metade da barra.
DOWNLOAD_WEIGHT_PER_GB: Final[float] = 0.5
# Manter a pasta de trabalho (áudio extraído, voz e fundo intermediários) para depuração.
KEEP_WORK_FILES: Final[bool] = False
# Liberar cada modelo de IA ao fim da sua etapa (o Demucs sai da GPU antes do Whisper
# entrar), para caber em GPUs de 4 GB. Com False, os modelos ficam carregados entre
# trabalhos, o que acelera vários vídeos seguidos em GPUs grandes.
RELEASE_MODELS_BETWEEN_STEPS: Final[bool] = True
# Pasta de trabalho temporária, criada (oculta) dentro da pasta de saída de cada vídeo.
WORK_DIRNAME: Final[str] = ".trabalho"
# Trabalho salvo para refazer as legendas sem processar o áudio de novo: uma pasta oculta dentro
# da pasta de saída, com o trabalho.json e alguns trechos curtos da voz de cada pessoa.
SAVED_JOB_DIRNAME: Final[str] = ".separador"
SAVED_JOB_FILENAME: Final[str] = "trabalho.json"
SAVED_JOB_FORMAT_VERSION: Final[int] = 1
SPEAKER_CLIP_FILENAME: Final[str] = "pessoa_{}.wav"
# Trechos para ouvir cada pessoa: até tantos, de falas com pelo menos este tempo, cortados no
# máximo e separados por um silêncio (segundos).
SPEAKER_CLIPS: Final[int] = 3
# Uma fala termina quando muda a pessoa ou depois de uma pausa assim (segundos).
SPEAKER_UTTERANCE_PAUSE_SECONDS: Final[float] = 1.0
SPEAKER_CLIP_MIN_SECONDS: Final[float] = 0.8
SPEAKER_CLIP_MAX_SECONDS: Final[float] = 3.5
SPEAKER_CLIP_GAP_SECONDS: Final[float] = 0.4
SPEAKER_CLIP_MARGIN_SECONDS: Final[float] = 0.15

# Arquivos SRT
# Gravação em UTF-8 com BOM e fim de linha CRLF: assim o Vegas e outros programas do
# Windows reconhecem a codificação e mostram os acentos corretamente.
SRT_ENCODING: Final[str] = "utf-8-sig"
SRT_NEWLINE: Final[str] = "\r\n"
# Leitura em UTF-8 aceitando arquivos com ou sem BOM ("utf-8-sig" remove o BOM se houver).
SRT_READ_ENCODING: Final[str] = "utf-8-sig"

# Entrada
SUPPORTED_VIDEO_EXTENSIONS: Final[tuple[str, ...]] = (
    ".mp4",
    ".mkv",
    ".mov",
    ".avi",
    ".wav",
    ".mp3",
    ".flac",
)


# Logging
LOG_FILENAME: Final[str] = "separador.log"
LOG_MAX_BYTES: Final[int] = 1_000_000  # 1 MB
LOG_BACKUP_COUNT: Final[int] = 3
LOG_CONSOLE_FORMAT: Final[str] = "%(levelname)s: %(message)s"
LOG_FILE_FORMAT: Final[str] = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
# Logger do huggingface_hub. Os avisos dele (como os que o servidor manda pedindo um
# HF_TOKEN, desnecessário para os modelos públicos) vão para o arquivo de log; no
# console da CLI só aparecem com --detalhes.
HUGGINGFACE_LOGGER: Final[str] = "huggingface_hub"
# Subpasta de app_data_dir() onde fica o arquivo de log.
LOG_DIRNAME: Final[str] = "logs"

# Códigos de saída da linha de comando
EXIT_OK: Final[int] = 0
EXIT_ERROR: Final[int] = 1  # todos os vídeos falharam (ou um erro antes de começar)
EXIT_USAGE: Final[int] = 2  # argumentos inválidos (o mesmo código do Typer/Click)
EXIT_PARTIAL: Final[int] = 3  # vários vídeos, e ao menos um falhou
EXIT_CANCELLED: Final[int] = 130  # Ctrl+C (convenção: 128 + SIGINT)


def translated_subtitles_filename(language: str, original: str = OUTPUT_SUBTITLES) -> str:
    """Nome do arquivo da legenda traduzida, por exemplo "legenda.en.srt"."""
    base = Path(original)
    return f"{base.stem}.{language}{base.suffix}"


def app_data_dir() -> Path:
    """Pasta de dados do aplicativo (só calcula o caminho; não cria a pasta).

    Windows: %LOCALAPPDATA%/<APP_NAME>; outros sistemas: ~/.local/share/<APP_NAME>.
    """
    platform = sys.platform  # variável evita que o mypy descarte um dos ramos
    if platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local) if local else Path.home() / "AppData" / "Local"
    else:
        base = Path.home() / ".local" / "share"
    return base / APP_NAME


def third_party_notices_path() -> Path:
    """LICENCAS-TERCEIROS.txt: ao lado dos executáveis no app empacotado; no código-fonte,
    na pasta packaging/ do repositório. O arquivo pode não existir (instalação sem ele).
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent / THIRD_PARTY_NOTICES_FILENAME
    return Path(__file__).resolve().parents[2] / "packaging" / THIRD_PARTY_NOTICES_FILENAME


def development_llama_dir() -> Path:
    """Onde packaging/llama_cpp.py deixa o llama.cpp no código-fonte do projeto."""
    return Path(__file__).resolve().parents[2] / "packaging" / "cache" / LLAMA_BUNDLED_DIRNAME


# Pesos dos modelos baixados (o cache do Hugging Face Hub aponta para cá).
MODELS_DIR: Final[Path] = app_data_dir() / "models"

# Separação (Demucs)
DEMUCS_VOICE_STEM: Final[str] = "vocals"  # os demais stems somados formam o fundo
# Janela que o modelo processa de cada vez, em segundos. 7,8 s é o máximo (e o padrão)
# do htdemucs; valores menores usam menos VRAM, com qualidade um pouco menor.
DEMUCS_SEGMENT_SECONDS: Final[float] = 7.8
# Sobreposição entre essas janelas internas (0,25 = padrão do demucs).
DEMUCS_OVERLAP: Final[float] = 0.25
# Deslocamentos aleatórios por janela (padrão do demucs). Mais = um pouco melhor e mais lento.
DEMUCS_SHIFTS: Final[int] = 1
# Trecho lido, separado e gravado por vez: limita o uso de memória em gravações longas
# e define a frequência do progresso e do cancelamento.
SEPARATION_CHUNK_SECONDS: Final[float] = 30.0
# Sobreposição entre trechos, unida com crossfade linear (esconde as emendas).
SEPARATION_CHUNK_OVERLAP_SECONDS: Final[float] = 2.0

# Transcrição (faster-whisper)
# Tipo numérico do modelo: float16 aproveita a GPU; int8 é o mais rápido na CPU.
WHISPER_COMPUTE_TYPES: Final[dict[Device, str]] = {
    Device.CUDA: "float16",
    Device.CPU: "int8",
}
# Candidatos avaliados a cada passo da decodificação; 5 é o padrão do Whisper e
# acerta mais que a busca gulosa (1), com custo moderado.
WHISPER_BEAM_SIZE: Final[int] = 5
# Tempo de cada palavra: necessário para montar e sincronizar as legendas.
WHISPER_WORD_TIMESTAMPS: Final[bool] = True
# Não usar o texto anterior como contexto: evita que um erro se propague e reduz
# os loops de repetição comuns em gameplay (música, silêncio, efeitos).
WHISPER_CONDITION_ON_PREVIOUS_TEXT: Final[bool] = False
# Detector de voz (Silero) antes do Whisper: pula trechos sem fala, onde o modelo
# costuma "alucinar" frases.
WHISPER_VAD_FILTER: Final[bool] = True
# Silêncio mínimo (ms) para o detector separar dois trechos de fala.
WHISPER_VAD_MIN_SILENCE_MS: Final[int] = 500
# Threads na CPU: metade dos núcleos lógicos (~ núcleos físicos); mais não acelera.
WHISPER_CPU_THREADS: Final[int] = max(1, (os.cpu_count() or 2) // 2)

# Nomes do glossário, repetidos ao Whisper em cada janela da segunda transcrição. Dentro de uma
# frase porque ele imita o estilo do que lê: com uma lista solta, acerta menos nomes. A frase em
# inglês não afeta os outros idiomas, porque dessa transcrição só se aproveitam os nomes.
WHISPER_HOTWORDS_FORMAT: Final[str] = "Hello, {}! Are you ready? Yes."
# Os nomes ocupam o espaço que o Whisper tem para o texto da janela (medido até 40 termos).
WHISPER_MAX_HOTWORDS: Final[int] = 40
# Da transcrição feita com os nomes só se aproveitam os trechos em que há um deles, no mesmo
# momento da outra (com esta folga), curtos e sem perder mais da metade das letras.
WHISPER_NAME_REGION_MAX_SECONDS: Final[float] = 4.0
WHISPER_NAME_TIME_TOLERANCE_SECONDS: Final[float] = 1.0
WHISPER_NAME_MIN_LENGTH: Final[float] = 0.5

# Palavra solta: sem pontuação final, longe da seguinte do mesmo segmento (pausa mínima, em
# segundos) e num lugar em que quase não há voz (parte do tempo dela). Só volta para a frase se
# for ouvida ali, do áudio um pouco antes dela até tantas palavras. Ver stray_words.py.
WHISPER_STRAY_WORD_PAUSE_SECONDS: Final[float] = 2.0
WHISPER_STRAY_WORD_MAX_VOICE: Final[float] = 0.35
WHISPER_STRAY_WORD_LISTEN_SECONDS: Final[float] = 1.0
WHISPER_STRAY_WORD_LISTEN_WORDS: Final[int] = 6
# Duração máxima que ela recebe ao voltar para junto da frase.
WHISPER_STRAY_WORD_MAX_SECONDS: Final[float] = 0.4
# Folga (segundos) em volta de um trecho ouvido de novo.
WHISPER_RELISTEN_MARGIN_SECONDS: Final[float] = 0.3
# Chance a partir da qual o detector considera que há voz (o padrão dele).
WHISPER_VOICE_THRESHOLD: Final[float] = 0.5

# Trecho sem pontuação: sequência de palavras sem nenhuma, longa demais para ser uma frase. É
# ouvido de novo, com até tantas palavras já pontuadas como contexto. Ver punctuation.py.
WHISPER_PLAIN_PASSAGE_MIN_WORDS: Final[int] = 20
# Em japonês e chinês, cada "palavra" do Whisper tem um ou dois caracteres.
WHISPER_PLAIN_PASSAGE_MIN_WORDS_UNSPACED: Final[int] = 45
WHISPER_PUNCTUATION_CONTEXT_WORDS: Final[int] = 60
# Parte mínima das palavras que precisa coincidir para valer a pontuação do que se ouviu de novo.
WHISPER_PUNCTUATION_MIN_SIMILARITY: Final[float] = 0.7
# Se ouvir de novo não adianta, uma pausa assim (segundos) vira fim de frase. Nos trechos bem
# pontuados que foram medidos, 89% das pausas com pontuação desse tamanho eram fim de frase.
WHISPER_SENTENCE_PAUSE_SECONDS: Final[float] = 1.0

# Filtro de alucinações (valores de referência do próprio Whisper).
# Segmento provavelmente sem fala: no_speech_prob acima E avg_logprob abaixo.
HALLUCINATION_NO_SPEECH_PROB: Final[float] = 0.6
HALLUCINATION_AVG_LOGPROB: Final[float] = -1.0
# Texto repetitivo demais (comprime muito, como "obrigado obrigado obrigado...").
HALLUCINATION_COMPRESSION_RATIO: Final[float] = 2.4

# Falas por pessoa (Nemotron-3-Diarization + CAM++)
DIARIZATION_SAMPLE_RATE: Final[int] = 16000  # taxa em que os dois modelos trabalham
# Threads na CPU: com mais de 8, o ganho medido é pequeno.
DIARIZATION_CPU_THREADS: Final[int] = min(8, max(1, (os.cpu_count() or 2) // 2))
# Pausa (segundos) que separa dois trechos de fala, cada um com a sua voz comparada.
DIARIZATION_PAUSE_SECONDS: Final[float] = 0.3
# Distância entre vozes (0 = iguais) até a qual dois trechos são da mesma pessoa. A distância
# aumenta um pouco quando o Nemotron diz que são pessoas diferentes.
DIARIZATION_VOICE_DISTANCE: Final[float] = 0.7
DIARIZATION_DISAGREEMENT_DISTANCE: Final[float] = 0.1
# Trechos e pessoas com menos fala que isto (segundos) não formam um falante novo: vão para o
# de voz mais parecida.
DIARIZATION_MIN_TURN_SECONDS: Final[float] = 1.0
DIARIZATION_MIN_SPEAKER_SECONDS: Final[float] = 1.5
# Nemotron-3-Diarization: valores da configuração do modelo (config.json da revisão fixada).
# Ele recebe quadros de 10 ms e os resume de 8 em 8 ("passos" de 80 ms).
NEMOTRON_MODEL_FILE: Final[str] = "onnx/model.onnx"
NEMOTRON_SPEAKERS: Final[int] = 8  # máximo de pessoas que ele distingue
NEMOTRON_EMBEDDING_SIZE: Final[int] = 512
NEMOTRON_FRAMES_PER_STEP: Final[int] = 8
NEMOTRON_CHUNK_STEPS: Final[int] = 340  # 27 s por vez
NEMOTRON_LOOKAHEAD_STEPS: Final[int] = 40  # 3 s adiante, só como contexto
# Memória entre os trechos: os passos recentes e, dos mais antigos, uma amostra de cada voz.
NEMOTRON_RECENT_STEPS: Final[int] = 40
NEMOTRON_UPDATE_STEPS: Final[int] = 300
NEMOTRON_CACHE_STEPS: Final[int] = 264

# Legendas
# Pontuação depois da qual uma quebra de linha fica natural.
SUBTITLE_BREAK_PUNCTUATION: Final[tuple[str, ...]] = (
    *(".", ",", ";", ":", "?", "!", "…"),
    *("。", "、", "，", "；", "：", "？", "！"),
)
# Pontuação que encerra uma frase (candidata a fechar o bloco).
SUBTITLE_SENTENCE_END: Final[tuple[str, ...]] = (".", "?", "!", "…", "。", "？", "！")
# Palavras curtas que ficam mal no fim de uma linha (artigos, preposições, conjunções).
SUBTITLE_WEAK_LINE_ENDINGS: Final[frozenset[str]] = frozenset(
    {"a", "o", "as", "os", "e", "de", "da", "do", "em", "um", "uma", "que"}
    | {"the", "an", "of", "to", "and", "in", "on", "at"}
)
# Quebras até este número de caracteres menos equilibradas que a melhor ainda contam
# como "equilibradas"; entre elas, decidem pontuação, palavra órfã e palavra fraca.
SUBTITLE_WRAP_BALANCE_TOLERANCE: Final[int] = 10
# Ao mudar de segmento do Whisper, fecha o bloco se ele já ocupa esta fração da capacidade.
SUBTITLE_SEGMENT_BREAK_MIN_FILL: Final[float] = 0.3
# Depois de pontuação final, fecha o bloco se ele já ocupa esta fração da capacidade.
SUBTITLE_SENTENCE_BREAK_MIN_FILL: Final[float] = 0.5
# Pontuação de oração (vírgula etc.): ponto de quebra bom, mas pior que fim de frase.
SUBTITLE_CLAUSE_PUNCTUATION: Final[tuple[str, ...]] = (",", ";", ":", "、", "，", "；", "：")

# Escolha do ponto de quebra quando um bloco fecha por falta de espaço.
# Cada candidato recebe uma nota (custo); vence o menor, e no empate o mais à frente.
# Só são candidatos os pontos em que o bloco fica com pelo menos esta fração da
# capacidade (max_lines × max_chars_per_line). O alvo é "metade", mas 0,45 dá folga para
# a primeira oração de uma fala típica, como "Okay guys, welcome back to the channel,"
# (39 de 84 caracteres = 46%), que com 0,5 nem seria considerada.
SUBTITLE_CUT_MIN_FILL: Final[float] = 0.45
# Bônus (subtrai do custo) para quebrar logo depois de pontuação final (. ? ! …).
SUBTITLE_CUT_SENTENCE_BONUS: Final[float] = 3.0
# Bônus para quebrar logo depois de pontuação de oração (, ; :).
SUBTITLE_CUT_CLAUSE_BONUS: Final[float] = 2.0
# Penalidade quando o bloco termina em palavra fraca (SUBTITLE_WEAK_LINE_ENDINGS).
SUBTITLE_CUT_WEAK_PENALTY: Final[float] = 2.0
# A sobra (palavras do ponto de quebra até o próximo fechamento natural: pausa, fim de
# frase ou troca de segmento) é "curta" abaixo desta fração da capacidade...
SUBTITLE_CUT_SHORT_TAIL_FRACTION: Final[float] = 0.3
# ...e uma sobra curta, que ficaria isolada na tela, recebe esta penalidade.
SUBTITLE_CUT_SHORT_TAIL_PENALTY: Final[float] = 3.0
# Se a sobra cabe num bloco, custo por diferença de tamanho entre os dois blocos
# (em frações da capacidade): equilibra bloco e sobra.
SUBTITLE_CUT_BALANCE_WEIGHT: Final[float] = 2.0
# Se a sobra não cabe num bloco, custo por espaço vazio no bloco (em frações da
# capacidade): sem como equilibrar, prefere aproveitar o bloco.
SUBTITLE_CUT_FILL_WEIGHT: Final[float] = 1.0
# Idiomas escritos sem espaços entre as palavras (código do Whisper): as palavras são
# juntadas direto e as linhas quebram entre caracteres. O coreano usa espaços e quebra entre
# palavras, como os idiomas latinos.
LANGUAGES_WITHOUT_SPACES: Final[frozenset[str]] = frozenset({"ja", "zh"})
# Máximo de caracteres por linha nos idiomas com limite próprio. Um caractere deles ocupa a
# largura de dois latinos e diz bem mais, por isso o limite é bem menor que os 42 do alfabeto
# latino. São os valores dos guias de legendas da Netflix: 13 para japonês, 16 para chinês
# simplificado e 16 para coreano. O máximo escolhido pelo usuário só vale se for menor.
SUBTITLE_LANGUAGE_MAX_CHARS: Final[dict[str, int]] = {"ja": 13, "zh": 16, "ko": 16}


def _language_limits_hint() -> str:
    """Por exemplo: "No máximo 13 em japonês, 16 em chinês e 16 em coreano."."""
    limits = [
        f"{limit} em {SPOKEN_LANGUAGES[language].lower()}"
        for language, limit in SUBTITLE_LANGUAGE_MAX_CHARS.items()
    ]
    return f"No máximo {', '.join(limits[:-1])} e {limits[-1]}."


SUBTITLE_LANGUAGE_LIMITS_HINT: Final[str] = _language_limits_hint()
# Velocidade de leitura nesses idiomas, em caracteres por segundo: 9 e 12 nos guias da Netflix
# para chinês e coreano; 4 é o valor usual em legendas japonesas. Só estende o bloco quando há
# espaço.
SUBTITLE_LANGUAGE_MAX_CHARS_PER_SECOND: Final[dict[str, float]] = {
    "ja": 4.0,
    "zh": 9.0,
    "ko": 12.0,
}
# Largura de letras latinas, números e espaços, contada em caracteres de largura inteira.
SUBTITLE_HALF_WIDTH: Final[float] = 0.5
# Equivalente a SUBTITLE_WRAP_BALANCE_TOLERANCE para as linhas curtas desses idiomas.
SUBTITLE_UNSPACED_BALANCE_TOLERANCE: Final[float] = 6
# Pontuação latina que o Whisper mistura nesses textos → a do idioma.
SUBTITLE_FULL_WIDTH_PUNCTUATION: Final[dict[str, dict[str, str]]] = {
    "ja": {",": "、", "?": "？", "!": "！"},
    "zh": {",": "，", "?": "？", "!": "！"},
}
# Nunca começam uma linha ou um bloco: pontuação de fechamento.
SUBTITLE_NO_LINE_START: Final[frozenset[str]] = frozenset(
    "。、，．！？：；…‥・」』）】》〉〕］｝”’.,!?:;)]}%％々"
)
# Nunca terminam uma linha ou um bloco: pontuação de abertura.
SUBTITLE_NO_LINE_END: Final[frozenset[str]] = frozenset("「『（【《〈〔［｛“‘([{")
# Kana pequenos e o sinal de alongamento: ficam junto do caractere anterior.
SUBTITLE_SMALL_KANA: Final[frozenset[str]] = frozenset(
    "ーぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ"
)
# Falas por pessoa: até este número de palavras "de outra pessoa" no meio de uma frase contínua
# é quase sempre engano; elas ficam com quem diz o resto da frase.
SUBTITLE_SPEAKER_FLICKER_WORDS: Final[int] = 2
# Pausa (segundos) a partir da qual um trecho curto no meio da frase pode ser de outra pessoa.
SUBTITLE_SPEAKER_FLICKER_PAUSE_SECONDS: Final[float] = 0.6
# Travessões que abrem a fala de cada pessoa num bloco de diálogo, na leitura de uma legenda.
SUBTITLE_DIALOGUE_DASHES: Final[tuple[str, ...]] = ("-", "–", "—")
# O que o aplicativo escreve antes de cada fala, conforme os guias da Netflix: hífen com espaço
# ou, nestes idiomas, colado. Em japonês (None), o guia pede uma pessoa por bloco.
SUBTITLE_DIALOGUE_DASH: Final[str] = "- "
SUBTITLE_LANGUAGE_DIALOGUE_DASH: Final[dict[str, str | None]] = {
    "en": "-",
    "de": "-",
    "zh": "-",
    "ja": None,
}
# Nome de quem fala no começo da fala (legenda para surdos e ensurdecidos), conforme os guias
# da Netflix: entre colchetes, sem dois-pontos; em japonês, entre parênteses largos. Só aparece
# quando muda quem fala. Sem nome dado pelo usuário, vale o genérico do idioma, com o número.
SPEAKER_LABEL_FORMAT: Final[str] = "[{}] "
SPEAKER_LANGUAGE_LABEL_FORMAT: Final[dict[str, str]] = {"ja": "（{}）", "zh": "[{}]"}
SPEAKER_GENERIC_NAME: Final[str] = "pessoa {}"
SPEAKER_LANGUAGE_GENERIC_NAME: Final[dict[str, str]] = {
    "en": "person {}",
    "es": "persona {}",
    "fr": "personne {}",
    "de": "Person {}",
    "it": "persona {}",
    "ru": "человек {}",
    "ja": "人物{}",
    "zh": "人物{}",
    "ko": "인물 {}",
}
SPEAKER_NAME_MAX_CHARS: Final[int] = 30
# Menor diferença de tempo usada para manter blocos com duração positiva e em ordem.
SUBTITLE_TIME_EPSILON: Final[float] = 0.001

# Glossário de nomes e termos: um JSON para cada um, em app_data_dir()/GLOSSARIES_DIRNAME
GLOSSARIES_DIRNAME: Final[str] = "glossarios"
GLOSSARY_SCHEMA_VERSION: Final[int] = 1
GLOSSARY_NAME_MAX_CHARS: Final[int] = 60
GLOSSARY_CSV_HEADER: Final[tuple[str, str, str]] = ("termo", "variacoes", "traducao")
# Primeira célula (em minúsculas) que indica uma linha de títulos, e não um termo.
GLOSSARY_CSV_HEADER_NAMES: Final[frozenset[str]] = frozenset(
    {"termo", "termos", "termo correto", "term", "nome"}
)
# Glossário: correção por semelhança de escrita. Valores conservadores: é melhor deixar um
# nome errado (dá para cadastrar a variação) do que trocar uma palavra certa.
# Semelhança = 1 - diferenças ÷ letras da palavra maior. "Gerald" e "Geralt": 0,83.
GLOSSARY_MIN_SIMILARITY: Final[float] = 0.8
GLOSSARY_MAX_EDITS: Final[int] = 2  # letras trocadas, a mais, a menos ou invertidas
# Idiomas em que só valem as variações cadastradas: sem espaços entre as palavras, nomes curtos
# demais (coreano) ou, no alemão, maiúscula em todo substantivo ("Gewalt" viraria "Geralt").
GLOSSARY_LANGUAGES_WITHOUT_SIMILARITY: Final[frozenset[str]] = frozenset({"ja", "zh", "ko", "de"})
# Palavras menores só são corrigidas pelas variações cadastradas: "Thom" e "Them", por exemplo.
GLOSSARY_SIMILAR_MIN_CHARS: Final[int] = 5
# Letras que costumam ter o mesmo som no começo de um nome ("Celia" e "Selia"). Fora delas, a
# primeira letra tem de ser igual.
GLOSSARY_SAME_SOUND_INITIALS: Final[tuple[str, ...]] = ("ckq", "cs", "gj", "vwb", "iy")
# Diferença só nestas letras, no fim da palavra, é flexão, e não erro: "Maria" e "Mario".
GLOSSARY_INFLECTION_LETTERS: Final[str] = "aeiouаеёийоуыьэюя"
# Declinação do russo: quantas letras podem sobrar depois do termo, e em termos de que tamanho.
CYRILLIC_ENDING_MAX_CHARS: Final[int] = 3
CYRILLIC_INFLECTED_MIN_CHARS: Final[int] = 4

# Tradução: junção dos blocos em frases
# Silêncio (segundos) entre dois blocos que separa frases mesmo sem pontuação final.
TRANSLATION_SENTENCE_GAP_SECONDS: Final[float] = 2.0
# Uma "frase" sem pontuação final é cortada, entre blocos, ao passar deste tamanho.
TRANSLATION_MAX_SENTENCE_CHARS: Final[int] = 400
# Abreviações cujo ponto não encerra a frase (em minúsculas).
TRANSLATION_ABBREVIATIONS: Final[frozenset[str]] = frozenset(
    {"mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "sr.", "sra.", "srta.", "dra.", "prof."}
)

# Tradução: divisão da frase traduzida entre os blocos originais. Cada divisão possível recebe
# um custo, e vence a menor. A distância é quanto o corte se afasta da proporção do texto
# original, em frações do tamanho médio de um pedaço, ao quadrado.
TRANSLATION_CUT_DISTANCE_WEIGHT: Final[float] = 4.0
TRANSLATION_CUT_SENTENCE_BONUS: Final[float] = 0.6  # corte depois de . ? ! …
TRANSLATION_CUT_CLAUSE_BONUS: Final[float] = 0.4  # corte depois de , ; :
TRANSLATION_CUT_WEAK_PENALTY: Final[float] = 0.5  # pedaço terminado em palavra fraca
TRANSLATION_CUT_OVERFLOW_PENALTY: Final[float] = 3.0  # pedaço que não cabe no bloco
TRANSLATION_CUT_EMPTY_PENALTY: Final[float] = 100.0  # bloco sem texto: só se faltar palavra

# Tradução: Hy-MT3 pelo llama-server (llama.cpp)
# Nomes dos idiomas de destino no pedido ao modelo, em inglês (o formato da ficha dele).
HY_MT_LANGUAGE_NAMES: Final[dict[str, str]] = {
    "pt": "Brazilian Portuguese",
    "en": "English",
    "es": "Spanish",
    "ja": "Japanese",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "ko": "Korean",
    "zh": "Simplified Chinese",
    "ru": "Russian",
}
# 0: a tradução mais provável. Com pedidos simultâneos, uma palavra ainda pode variar.
HY_MT_TEMPERATURE: Final[float] = 0.0
HY_MT_REPEAT_PENALTY: Final[float] = 1.05  # da ficha do modelo
HY_MT_MAX_OUTPUT_TOKENS: Final[int] = 1024
# Frases traduzidas ao mesmo tempo, e o contexto (pedido + resposta) de cada uma, em tokens.
HY_MT_PARALLEL_REQUESTS: Final[int] = 4
HY_MT_CONTEXT_TOKENS: Final[int] = 2048
LLAMA_SERVER_NAME: Final[str] = "llama-server"
LLAMA_DIR_ENV_VAR: Final[str] = "SEPARADOR_LLAMA_DIR"
LLAMA_BUNDLED_DIRNAME: Final[str] = "llama"  # pasta ao lado do .exe
LLAMA_HOST: Final[str] = "127.0.0.1"
# Prazo para o modelo carregar (a primeira leitura de um arquivo de 5 GB pode demorar).
LLAMA_START_TIMEOUT_SECONDS: Final[float] = 300.0
# Prazo de uma frase: o modelo maior, na CPU de um PC lento, leva bem menos que isto.
LLAMA_REQUEST_TIMEOUT_SECONDS: Final[float] = 600.0
LLAMA_POLL_SECONDS: Final[float] = 0.1
LLAMA_OUTPUT_TAIL_LINES: Final[int] = 30

# Bibliotecas CUDA 12 do CTranslate2 no Windows (wheel nvidia-cublas-cu12), na ordem
# de carregamento: cublasLt antes do cublas, que depende dele.
CUBLAS12_PACKAGE: Final[str] = "nvidia.cublas"
CUBLAS12_DLLS: Final[tuple[str, ...]] = ("cublasLt64_12.dll", "cublas64_12.dll")
