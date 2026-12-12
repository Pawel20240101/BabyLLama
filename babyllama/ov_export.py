"""Eksport wytrenowanej BabyLLaMA do OpenVINO i uruchomienie na CPU, Intel Arc (GPU) albo NPU.

Wymaga modelu zapisanego przez model.export_hf() (format Hugging Face Llama).
Nie importuje torch - można używać niezależnie od wybranej wersji PyTorch.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def export_openvino(hf_dir: str | Path, out_dir: str | Path, weight_format: str = "fp16") -> Path:
    """weight_format: fp16 (dokładny), int8, int4 (mniejszy i szybszy; zalecany dla NPU)."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cli = Path(sys.executable).with_name("optimum-cli.exe" if sys.platform == "win32" else "optimum-cli")
    cmd = [str(cli), "export", "openvino", "--model", str(hf_dir),
           "--task", "text-generation-with-past", "--weight-format", weight_format]
    if weight_format == "int4":
        cmd += ["--sym", "--group-size", "-1" if _small(hf_dir) else "128", "--ratio", "1.0"]
    cmd.append(str(out_dir))
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not (out_dir / "openvino_model.xml").exists():
        raise RuntimeError(f"Eksport nie powiódł się:\n{res.stderr[-2000:]}")
    return out_dir


def _small(hf_dir) -> bool:
    import json

    cfg = json.loads((Path(hf_dir) / "config.json").read_text(encoding="utf-8"))
    return cfg["hidden_size"] < 1024  # małe macierze nie dzielą się na grupy po 128


def run_openvino(ov_dir: str | Path, prompt: str, devices=("CPU", "GPU", "NPU"), max_new_tokens: int = 64):
    """Generuje tekst na każdym urządzeniu i zwraca {urządzenie: (tekst, tokeny/s, ms do 1. tokenu)}."""
    import openvino_genai as ov_genai

    results = {}
    for dev in devices:
        try:
            pipe = ov_genai.LLMPipeline(str(ov_dir), dev)
            cfg = pipe.get_generation_config()
            cfg.max_new_tokens = max_new_tokens
            res = pipe.generate([prompt], cfg)
            m = res.perf_metrics
            results[dev] = (res.texts[0], m.get_throughput().mean, m.get_ttft().mean)
            print(f"{dev:<4} {m.get_throughput().mean:7.1f} tok/s | pierwszy token {m.get_ttft().mean:6.1f} ms")
        except Exception as e:  # noqa: BLE001
            results[dev] = (None, None, None)
            lines = [ln.strip() for ln in str(e).splitlines() if ln.strip() and not ln.startswith("Exception from")]
            print(f"{dev:<4} błąd: {(lines[-1] if lines else str(e))[:200]}")
            if dev == "NPU":
                print("     (znany problem wtyczki NPU z bardzo małymi modelami, np. 'tiny'; 'small' działa)")
    return results
