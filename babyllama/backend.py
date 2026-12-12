"""Wybór wersji PyTorch i najszybszego urządzenia: CPU, Intel Arc (XPU) albo NVIDIA (CUDA).

PyTorch nie ma jednej kompilacji obsługującej jednocześnie CUDA i Intel XPU, dlatego venv_uni
zawiera dwie:
  * "cuda" - główna instalacja (venv_uni/Lib/site-packages): CUDA 13.0 + CPU,
  * "xpu"  - venv_uni/torch_xpu: Intel Arc + CPU.
Do jednego procesu można załadować tylko jedną z nich, więc test urządzeń uruchamia każdą
w osobnym podprocesie (babyllama/probe.py), a potem wybrana wersja jest aktywowana
w bieżącym procesie - zanim cokolwiek zaimportuje torch.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

XPU_DIR = Path(sys.prefix) / "torch_xpu"
PROJECT_DIR = Path(__file__).resolve().parent.parent


def available_backends() -> list[str]:
    return ["cuda", "xpu"] if XPU_DIR.exists() else ["cuda"]


def current_backend() -> str | None:
    """Wersja PyTorch załadowana w tym procesie (None - jeszcze nie załadowano)."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    return "xpu" if "+xpu" in torch.__version__ else "cuda"


def activate(backend: str) -> None:
    """Ustawia wersję PyTorch dla bieżącego procesu. Wywołaj przed `import torch`."""
    if backend not in ("cuda", "xpu", "cpu"):
        raise ValueError(f"Nieznany backend: {backend!r} (dozwolone: cuda, xpu, cpu)")
    backend = "cuda" if backend == "cpu" else backend  # CPU obsługuje główna instalacja
    loaded = current_backend()
    if loaded is not None:
        if loaded != backend:
            raise RuntimeError(
                f"PyTorch jest już załadowany w wersji '{loaded}', a potrzebna jest '{backend}'. "
                "Uruchom ponownie kernel (Restart) i wykonaj komórki od początku."
            )
        return
    if backend == "xpu":
        if not XPU_DIR.exists():
            raise RuntimeError(f"Brak PyTorch XPU w {XPU_DIR}. Uruchom instaluj_venv_uni.ps1.")
        if str(XPU_DIR) not in sys.path:
            sys.path.insert(0, str(XPU_DIR))
    os.environ["BABYLLAMA_BACKEND"] = backend  # dziedziczą to podprocesy


# --------------------------------------------------------------------------- test urządzeń

@dataclass
class DeviceInfo:
    device: str            # "cpu", "xpu:0", "cuda:0"
    backend: str           # "cuda" albo "xpu" - wersja PyTorch, której wymaga
    name: str
    memory_gb: float | None
    fp32_tflops: float | None = None
    bf16_tflops: float | None = None
    train_ok: bool = False
    train_dtype: str | None = None   # najlepszy typ do treningu: bf16 / fp16 / fp32
    error: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def score(self) -> float:
        """Szacowana szybkość treningu: TFLOPS w typie użytym do treningu."""
        if not self.train_ok:
            return 0.0
        if self.train_dtype in ("bf16", "fp16") and self.bf16_tflops:
            return self.bf16_tflops
        return self.fp32_tflops or 0.0


def probe_devices(timeout: float = 300, verbose: bool = True) -> list[DeviceInfo]:
    """Uruchamia test w każdej wersji PyTorch (osobne podprocesy) i zwraca listę urządzeń."""
    devices: list[DeviceInfo] = []
    for backend in available_backends():
        env = dict(os.environ, BABYLLAMA_BACKEND=backend, PYTHONWARNINGS="ignore")
        cmd = [sys.executable, "-m", "babyllama.probe", "--backend", backend]
        if verbose:
            print(f"Test PyTorch '{backend}' ...", flush=True)
        try:
            out = subprocess.run(cmd, cwd=PROJECT_DIR, env=env, capture_output=True, text=True,
                                 timeout=timeout, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            print(f"  przekroczono czas ({timeout} s)")
            continue
        line = next((ln for ln in reversed(out.stdout.splitlines()) if ln.startswith("{")), None)
        if out.returncode != 0 or line is None:
            print(f"  błąd testu ({backend}): {out.stderr.strip().splitlines()[-1:] or out.returncode}")
            continue
        data = json.loads(line)
        for d in data["devices"]:
            # CPU mierzymy tylko raz - w głównej instalacji
            if d["device"] == "cpu" and backend != "cuda":
                continue
            devices.append(DeviceInfo(**d))
        for note in data.get("notes", []):
            if verbose:
                print(f"  {note}")
    return devices


def print_devices(devices: list[DeviceInfo]) -> None:
    def f(x, spec=".2f"):
        return format(x, spec) if x is not None else "-"

    print(f"\n{'urządzenie':<8} {'nazwa':<34} {'pamięć GB':>9} {'FP32 TFLOPS':>12} "
          f"{'BF16 TFLOPS':>12} {'trening':>9} {'ocena':>7}")
    for d in sorted(devices, key=lambda d: -d.score):
        train = d.train_dtype if d.train_ok else "NIE"
        print(f"{d.device:<8} {d.name[:34]:<34} {f(d.memory_gb, '.1f'):>9} {f(d.fp32_tflops):>12} "
              f"{f(d.bf16_tflops):>12} {train:>9} {d.score:>7.2f}")
        if d.error:
            print(f"         uwaga: {d.error}")


def choose_device(devices: list[DeviceInfo], force: str | None = None) -> DeviceInfo:
    """Najszybsze urządzenie, które przeszło test treningu. `force` = "cpu"/"xpu"/"cuda"/"cuda:1"."""
    usable = [d for d in devices if d.train_ok]
    if force:
        match = [d for d in usable if d.device == force or d.device.split(":")[0] == force]
        if not match:
            raise RuntimeError(f"Urządzenie '{force}' nie jest dostępne albo nie przeszło testu.")
        return match[0]
    if not usable:
        raise RuntimeError("Żadne urządzenie nie przeszło testu treningu.")
    return max(usable, key=lambda d: d.score)


def select_and_activate(force: str | None = None, verbose: bool = True) -> DeviceInfo:
    """Test wszystkich urządzeń + wybór najszybszego + aktywacja właściwej wersji PyTorch."""
    devices = probe_devices(verbose=verbose)
    if verbose:
        print_devices(devices)
    best = choose_device(devices, force)
    activate(best.backend)
    if verbose:
        print(f"\nWybrane urządzenie: {best.device} ({best.name}), trening w {best.train_dtype}")
    return best
