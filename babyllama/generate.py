"""Generowanie tekstu.

Model jest kopiowany do `transformers.LlamaForCausalLM` (te same wagi), więc generowanie
korzysta z gotowego generate(): pamięć KV (KV cache), temperatura, top-k, top-p. To zastępuje
ręczną pętlę z kursu, która miała błąd w top-k (losowała indeks wśród k najlepszych,
a nie numer tokenu w słowniku) i liczyła cały kontekst od nowa przy każdym tokenie.
"""

from __future__ import annotations

import torch

from .model import to_hf_llama


@torch.no_grad()
def generate(model, tokenizer, prompt: str, max_new_tokens: int = 64, temperature: float = 0.8,
             top_k: int | None = 50, top_p: float | None = 0.95, greedy: bool = False, hf_model=None) -> str:
    hf = hf_model or to_hf_llama(model)
    device = next(hf.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    out = hf.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=not greedy,
        temperature=temperature if not greedy else None,
        top_k=top_k if not greedy else None,
        top_p=top_p if not greedy else None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(out[0], skip_special_tokens=True)
