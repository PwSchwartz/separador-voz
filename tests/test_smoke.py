"""Testes básicos: o pacote importa e expõe nome e versão."""

import separador
from separador import config


def test_package_imports() -> None:
    assert separador.__version__ == "0.1.0"


def test_app_name_exists() -> None:
    assert config.APP_NAME == "Separador de Voz e Legendas"
    assert separador.__version__ == config.APP_VERSION
