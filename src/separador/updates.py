"""Aviso de versão nova: consulta a última Release publicada no GitHub.

Só avisa: nada é baixado nem instalado. O pedido é um GET à API pública do GitHub, sem login,
com o nome e a versão do aplicativo no User-Agent e nenhum outro dado. Qualquer falha (sem
internet, demora, limite de pedidos do GitHub, resposta estranha) vira "não foi possível
verificar", registrada só no log.
"""

import json
import logging
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
from typing import Any

from separador import config
from separador.models import UpdateCheck, UpdateStatus

logger = logging.getLogger(__name__)

# (url, timeout em segundos, cabeçalhos) → corpo da resposta; os testes trocam por um falso.
Fetch = Callable[[str, float, Mapping[str, str]], bytes]
Version = tuple[int, ...]

_VERSION = re.compile(r"v?(\d+(?:\.\d+)*)")
_HEADERS = {
    "Accept": "application/vnd.github+json",
    "User-Agent": config.UPDATE_USER_AGENT,
}


def parse_version(text: str) -> Version | None:
    """ "v3.10.0" → (3, 10, 0); None se não for um número de versão."""
    match = _VERSION.fullmatch(text.strip())
    if match is None:
        return None
    numbers = [int(part) for part in match.group(1).split(".")]
    while len(numbers) > 1 and numbers[-1] == 0:  # 3.4 e 3.4.0 são a mesma versão
        numbers.pop()
    return tuple(numbers)


def is_newer(candidate: str, current: str) -> bool:
    """Indica se `candidate` é uma versão posterior a `current` (falso se alguma for inválida)."""
    new, old = parse_version(candidate), parse_version(current)
    return new is not None and old is not None and new > old


def is_check_due(last_check: datetime | None, now: datetime) -> bool:
    """A verificação automática só acontece se a última foi há mais de 24 h (ou nunca)."""
    if last_check is None or last_check > now:  # relógio voltou: melhor verificar
        return True
    return now - last_check >= timedelta(hours=config.UPDATE_CHECK_INTERVAL_HOURS)


def http_get(url: str, timeout: float, headers: Mapping[str, str]) -> bytes:
    """O corpo da resposta; erros de rede e códigos de erro viram exceções do urllib."""
    request = urllib.request.Request(url, headers=dict(headers))
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body: bytes = response.read()
        return body


def check_for_update(current: str = config.APP_VERSION, fetch: Fetch = http_get) -> UpdateCheck:
    """Consulta a última Release; nunca lança exceção."""
    try:
        body = fetch(config.UPDATE_API_URL, config.UPDATE_TIMEOUT_SECONDS, _HEADERS)
        result = _compared(json.loads(body.decode("utf-8")), current)
    except urllib.error.HTTPError as error:
        logger.warning("Versão nova: o GitHub respondeu %s %s.", error.code, error.reason)
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        logger.warning("Versão nova: sem acesso à página de versões (%s).", error)
    except (ValueError, TypeError, KeyError) as error:
        logger.warning("Versão nova: resposta inesperada do GitHub (%s).", error)
    else:
        logger.info("Versão nova: %s (esta é a %s).", result.status, current)
        return result
    return UpdateCheck(UpdateStatus.FAILED)


def _compared(release: Any, current: str) -> UpdateCheck:
    """A Release da resposta comparada com a versão atual; lança ValueError se for estranha."""
    if not isinstance(release, dict):
        raise ValueError("a resposta não é um objeto")
    if release.get("draft") or release.get("prerelease"):
        raise ValueError("a última Release é um rascunho ou uma pré-versão")
    tag, url, notes = release["tag_name"], release["html_url"], release.get("body") or ""
    if not isinstance(tag, str) or parse_version(tag) is None:
        raise ValueError(f"versão inválida: {tag!r}")
    if not isinstance(url, str) or not url.startswith(config.REPOSITORY_URL + "/"):
        raise ValueError(f"endereço inesperado: {url!r}")
    if not isinstance(notes, str):
        raise TypeError("notas da versão inválidas")
    version = tag.strip().removeprefix("v")
    status = UpdateStatus.NEWER if is_newer(tag, current) else UpdateStatus.CURRENT
    return UpdateCheck(status, version, url, notes.strip())
