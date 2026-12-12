"""Test dostępności i wydajności urządzeń dla jednej wersji PyTorch.

Uruchamiany przez backend.probe_devices() w osobnym procesie:
  python -m babyllama.probe --backend cuda|xpu
Ostatnia linia wyjścia to JSON z listą urządzeń.

Dla każdego urządzenia:
  1. mnożenie macierzy FP32 i BF16 (TFLOPS, mediana z kilku powtórzeń),
  2. mini-trening: forward + backward + krok AdamW małej warstwy transformera
     z autocast - sprawdza, czy wszystkie potrzebne operacje działają.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time


def cpu_name() -> str:
    try:  # Windows: pełna nazwa procesora z rejestru
        import winreg

        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except Exception:  # noqa: BLE001
        import platform

        return platform.processor() or "CPU"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", required=True, choices=["cuda", "xpu"])
    args = p.parse_args()

    from babyllama.backend import activate

    activate(args.backend)
    import torch

    notes = [f"PyTorch {torch.__version__}"]
    devices = []

    def sync(dev):
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elif dev.type == "xpu":
            torch.xpu.synchronize(dev)

    def matmul_tflops(dev, dtype, n, repeats=5):
        a = torch.randn(n, n, device=dev, dtype=dtype)
        b = torch.randn(n, n, device=dev, dtype=dtype)
        for _ in range(2):
            a @ b
        sync(dev)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            a @ b
            sync(dev)
            times.append(time.perf_counter() - t0)
        return 2 * n**3 / statistics.median(times) / 1e12

    def train_test(dev, dtype_name):
        """Krok treningu warstwy transformera; zwraca True, jeśli strata jest skończona."""
        torch.manual_seed(0)
        layer = torch.nn.TransformerEncoderLayer(256, 4, 512, batch_first=True, norm_first=True).to(dev)
        head = torch.nn.Linear(256, 1000).to(dev)
        params = list(layer.parameters()) + list(head.parameters())
        opt = torch.optim.AdamW(params, lr=1e-3)
        x = torch.randn(4, 128, 256, device=dev)
        y = torch.randint(0, 1000, (4, 128), device=dev)
        mask = torch.nn.Transformer.generate_square_subsequent_mask(128, device=dev)
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_name]
        scaler = torch.amp.GradScaler(dev.type) if dtype_name == "fp16" else None
        for _ in range(2):
            with torch.autocast(dev.type, dtype=dtype, enabled=dtype_name != "fp32"):
                out = head(layer(x, src_mask=mask, is_causal=True))
                loss = torch.nn.functional.cross_entropy(out.float().view(-1, 1000), y.view(-1))
            opt.zero_grad()
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
        sync(dev)
        return bool(torch.isfinite(loss).item())

    def bf16_supported(dev):
        try:
            if dev.type == "cuda":
                return torch.cuda.is_bf16_supported()
            if dev.type == "xpu":
                return torch.xpu.is_bf16_supported()
        except Exception:  # noqa: BLE001
            return False
        return True  # CPU: bf16 działa (emulowane, jeśli brak AMX/AVX512-BF16)

    def measure(dev, name, memory_gb, n):
        info = {"device": str(dev) if dev.type == "cpu" else f"{dev.type}:{dev.index or 0}",
                "backend": args.backend, "name": name, "memory_gb": memory_gb}
        errors = []
        try:
            info["fp32_tflops"] = round(matmul_tflops(dev, torch.float32, n), 3)
        except Exception as e:  # noqa: BLE001
            errors.append(f"FP32: {type(e).__name__}: {e}")
        if bf16_supported(dev):
            try:
                info["bf16_tflops"] = round(matmul_tflops(dev, torch.bfloat16, n), 3)
            except Exception as e:  # noqa: BLE001
                errors.append(f"BF16: {type(e).__name__}: {e}")
        # Na CPU mieszana precyzja zwykle nie przyspiesza (brak AMX w Core Ultra) - trenujemy w FP32.
        if dev.type == "cpu":
            candidates = ["fp32"]
        elif info.get("bf16_tflops"):
            candidates = ["bf16", "fp16", "fp32"]
        else:
            candidates = ["fp16", "fp32"]
        for dt in candidates:
            try:
                if train_test(dev, dt):
                    info["train_ok"], info["train_dtype"] = True, dt
                    break
                errors.append(f"trening {dt}: strata nieskończona")
            except Exception as e:  # noqa: BLE001
                errors.append(f"trening {dt}: {type(e).__name__}: {str(e)[:150]}")
        if errors:
            info["error"] = "; ".join(errors)
        devices.append(info)

    if args.backend == "cuda":
        measure(torch.device("cpu"), cpu_name(), None, 1024)
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                prop = torch.cuda.get_device_properties(i)
                measure(torch.device("cuda", i), prop.name, round(prop.total_memory / 2**30, 1), 4096)
        else:
            reason = "nie wykryto karty NVIDIA (odłączona lub brak sterownika)"
            if torch.version.cuda:
                reason += f"; PyTorch zbudowany dla CUDA {torch.version.cuda}"
            notes.append(f"CUDA niedostępne: {reason}")
    else:
        if torch.xpu.is_available():
            for i in range(torch.xpu.device_count()):
                prop = torch.xpu.get_device_properties(i)
                measure(torch.device("xpu", i), prop.name, round(prop.total_memory / 2**30, 1), 4096)
        else:
            notes.append("XPU niedostępne: brak karty Intel Arc lub sterownika")

    print(json.dumps({"devices": devices, "notes": notes}))


if __name__ == "__main__":
    main()
