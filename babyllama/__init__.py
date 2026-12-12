"""BabyLLaMA - mały model językowy w architekturze LLaMA, napisany od zera.

Ważne: w venv_uni są dwie wersje PyTorch (CUDA i Intel XPU). Wersję wybiera się
PRZED pierwszym `import torch` funkcją `babyllama.backend.activate(...)` albo zmienną
środowiskową BABYLLAMA_BACKEND=cuda|xpu (ustawianą automatycznie dla podprocesów).
"""

import os as _os

if _os.environ.get("BABYLLAMA_BACKEND"):
    from .backend import activate as _activate

    _activate(_os.environ["BABYLLAMA_BACKEND"])
