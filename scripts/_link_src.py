"""Alias heredado del enlazador de DAG.

El one-liner original referenciaba `txt` antes de definirlo (NameError) y
aduplicaba la lógica de `link_causal_dags.py`. Se conserva el nombre por si
algún flujo antiguo lo invoca, pero la implementación vive en el módulo real.
"""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("link_causal_dags.py")), run_name="__main__")
