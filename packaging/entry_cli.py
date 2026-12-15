"""Ponto de entrada do executável da linha de comando (empacotado pelo PyInstaller)."""

from separador import config
from separador.cli import app

if __name__ == "__main__":
    app(prog_name=config.CLI_EXECUTABLE_NAME)
