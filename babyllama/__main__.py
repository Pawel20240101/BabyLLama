"""Trening BabyLLaMA z linii komend - to samo, co robi notebook BabyLLaMA.ipynb.

  python -m babyllama --probe-only                 # tylko test urządzeń
  python -m babyllama                              # najszybsze urządzenie, domyślny rozmiar modelu
  python -m babyllama --device xpu --preset small --steps 3000
  python -m babyllama --device cuda --preset base --train-split "train[:10%]"
"""

from __future__ import annotations

import argparse
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="auto", help="auto / cpu / xpu / cuda / cuda:1")
    p.add_argument("--probe-only", action="store_true")
    p.add_argument("--preset", help="tiny / small / base / course (domyślnie zależnie od urządzenia)")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--train-split", default="train[:2%]")
    p.add_argument("--valid-split", default="validation[:20%]")
    p.add_argument("--out", default="artifacts")
    args = p.parse_args()

    # 1. Wybór urządzenia i wersji PyTorch - przed importem torch
    from babyllama.backend import select_and_activate

    best = select_and_activate(force=None if args.device == "auto" else args.device)
    if args.probe_only:
        return

    # 2. Dopiero teraz moduły korzystające z torch
    from pathlib import Path

    from babyllama.config import DEFAULT_PRESET, preset
    from babyllama.data import get_tokenizer, load_code_datasets, pack_dataset
    from babyllama.generate import generate
    from babyllama.model import BabyLlamaForCausalLM, export_hf
    from babyllama.train import TrainConfig, train

    out = Path(args.out)
    preset_name = args.preset or DEFAULT_PRESET[best.device.split(":")[0]]
    train_raw, valid_raw = load_code_datasets(args.train_split, args.valid_split)
    base_cfg = preset(preset_name)
    tok = get_tokenizer(train_raw, out / f"tokenizer_{base_cfg.vocab_size}", vocab_size=base_cfg.vocab_size)
    cfg = preset(preset_name, vocab_size=len(tok), bos_token_id=tok.bos_token_id,
                 eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    train_ds = pack_dataset(train_raw, tok, cfg.max_position_embeddings)
    valid_ds = pack_dataset(valid_raw, tok, cfg.max_position_embeddings)

    model = BabyLlamaForCausalLM(cfg)
    tcfg = TrainConfig(max_steps=args.steps, batch_size=args.batch_size, grad_accum=args.grad_accum,
                       learning_rate=args.lr, precision=best.train_dtype or "auto",
                       out_dir=str(out / f"checkpoint_{preset_name}"))
    train(model, train_ds, valid_ds, best.device, tcfg, tokenizer=tok)

    print("\nPrzykład generowania:")
    print(generate(model, tok, "import numpy as np\n", max_new_tokens=60))
    hf_dir = export_hf(model, tok, out / f"babyllama_{preset_name}_hf")
    print(f"\nModel w formacie Hugging Face Llama: {hf_dir}")


if __name__ == "__main__":
    sys.exit(main())
