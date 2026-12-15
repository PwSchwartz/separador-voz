"""Ponto de entrada do executável da interface gráfica (empacotado pelo PyInstaller)."""

import sys

from separador.gui.app import main

if __name__ == "__main__":
    sys.exit(main())
