"""Obejścia problemów bibliotek na Windows z Intel Arc."""

from __future__ import annotations

import os
import shutil


def triton_usable() -> bool:
    """Triton kompiluje przy pierwszym użyciu mały moduł C - na Windows potrzebuje kompilatora w PATH."""
    return bool(os.environ.get("CC") or shutil.which("cl") or shutil.which("gcc") or shutil.which("clang"))


def disable_trl_triton_without_compiler(verbose: bool = True) -> bool:
    """TRL >= 1.x liczy stratę jądrem Triton zawsze, gdy Triton jest zainstalowany (a w PyTorch XPU jest).

    Bez kompilatora C kończy się to błędem 'Failed to find C compiler'. Wtedy przełączamy TRL na
    zwykłą implementację w PyTorch (wynik ten sam, trochę wolniej). Zwraca True, jeśli wyłączono.
    """
    if triton_usable():
        return False
    try:
        import trl.kernels.chunked_logprob as chunked
    except ImportError:
        return False
    chunked._TRITON_AVAILABLE = False
    if verbose:
        print("Triton wyłączony w TRL (brak kompilatora C w PATH) - używam implementacji PyTorch.")
    return True
