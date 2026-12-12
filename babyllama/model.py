"""Model BabyLLaMA: dekoder w architekturze LLaMA-2, napisany od zera w PyTorch.

Elementy architektury:
  * RMSNorm przed każdą podwarstwą (pre-norm) zamiast LayerNorm po niej,
  * RoPE - pozycja tokenu kodowana obrotem wektorów zapytań i kluczy,
  * GQA (grouped-query attention) - mniej głowic klucz-wartość niż głowic zapytań,
  * SwiGLU w warstwie MLP: down(SiLU(gate(x)) * up(x)), bez biasów.

Nazwy warstw są identyczne jak w `transformers.LlamaForCausalLM`, dzięki czemu:
  * tests/test_model.py porównuje wynik z oryginalną implementacją Hugging Face,
  * `to_hf_llama()` daje gotowy model HF (generate() z KV cache, eksport do OpenVINO, Hub).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .config import BabyLlamaConfig


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)  # x / sqrt(średnia(x^2) + eps)
        return self.weight * x.to(dtype)


class RotaryEmbedding(nn.Module):
    """Zwraca cos i sin kątów obrotu dla podanych pozycji tokenów."""

    def __init__(self, head_dim: int, base: float = 10_000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype):
        # position_ids: (B, T) -> kąty (B, T, head_dim/2)
        freqs = position_ids[..., None].float() * self.inv_freq.to(position_ids.device)
        emb = torch.cat((freqs, freqs), dim=-1)  # (B, T, head_dim)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q, k, cos, sin):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)  # (B, 1, T, hd) - wspólne dla wszystkich głowic
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """(B, n_kv, T, hd) -> (B, n_kv * n_rep, T, hd): każda para K/V obsługuje n_rep głowic zapytań."""
    if n_rep == 1:
        return x
    b, n_kv, t, hd = x.shape
    return x[:, :, None].expand(b, n_kv, n_rep, t, hd).reshape(b, n_kv * n_rep, t, hd)


class Attention(nn.Module):
    def __init__(self, config: BabyLlamaConfig):
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.dropout = config.attention_dropout
        h = config.hidden_size
        self.q_proj = nn.Linear(h, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(h, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(h, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, h, bias=False)

    def forward(self, x, cos, sin, attn_mask: torch.Tensor | None = None):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)     # (B, nh, T, hd)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B, nkv, T, hd)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        k, v = repeat_kv(k, self.n_rep), repeat_kv(v, self.n_rep)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            is_causal=attn_mask is None,  # bez paddingu: szybka ścieżka z wbudowaną maską przyczynową
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.o_proj(y.transpose(1, 2).reshape(b, t, -1))


class MLP(nn.Module):
    def __init__(self, config: BabyLlamaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, config: BabyLlamaConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MLP(config)

    def forward(self, x, cos, sin, attn_mask=None):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, attn_mask)  # połączenie rezydualne
        return x + self.mlp(self.post_attention_layernorm(x))


class BabyLlamaModel(nn.Module):
    def __init__(self, config: BabyLlamaConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config.head_dim, config.rope_theta)

    def forward(self, input_ids, attention_mask=None, position_ids=None):
        b, t = input_ids.shape
        x = self.embed_tokens(input_ids)
        if position_ids is None:
            position_ids = torch.arange(t, device=input_ids.device).unsqueeze(0).expand(b, t)
        cos, sin = self.rotary_emb(position_ids, x.dtype)
        mask = build_attention_mask(attention_mask, t, input_ids.device)
        for layer in self.layers:
            x = layer(x, cos, sin, mask)
        return self.norm(x)


def build_attention_mask(attention_mask: torch.Tensor | None, t: int, device) -> torch.Tensor | None:
    """Maska przyczynowa połączona z maską paddingu: (B, 1, T, T), True = wolno patrzeć.

    Zwraca None, gdy nie ma paddingu - wtedy SDPA używa szybszej ścieżki is_causal=True.
    """
    if attention_mask is None or bool(attention_mask.all()):
        return None
    causal = torch.ones(t, t, dtype=torch.bool, device=device).tril()
    mask = causal[None, None] & attention_mask[:, None, None, :].bool()
    # Token-wypełniacz musi widzieć choć jedną pozycję, inaczej softmax daje NaN.
    return mask | torch.eye(t, dtype=torch.bool, device=device)[None, None]


@dataclass
class CausalLMOutput:
    loss: torch.Tensor | None
    logits: torch.Tensor


class BabyLlamaForCausalLM(nn.Module):
    def __init__(self, config: BabyLlamaConfig):
        super().__init__()
        self.config = config
        self.model = BabyLlamaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())  # wspólne wagi liczone raz

    def forward(self, input_ids, attention_mask=None, position_ids=None, labels=None) -> CausalLMOutput:
        hidden = self.model(input_ids, attention_mask, position_ids)
        logits = self.lm_head(hidden).float()
        loss = None
        if labels is not None:
            # Przesunięcie: token na pozycji i przewiduje token i+1.
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return CausalLMOutput(loss=loss, logits=logits)

    # ------------------------------------------------------------------ zapis / odczyt

    def save(self, directory: str | Path) -> None:
        from safetensors.torch import save_model

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.config.save(directory)
        save_model(self, str(directory / "babyllama.safetensors"))

    @classmethod
    def load(cls, directory: str | Path, device="cpu") -> "BabyLlamaForCausalLM":
        from safetensors.torch import load_model

        model = cls(BabyLlamaConfig.load(directory))
        load_model(model, str(Path(directory) / "babyllama.safetensors"), device=str(device))
        return model.to(device)


# --------------------------------------------------------------------------- Hugging Face

def hf_llama_config(config: BabyLlamaConfig):
    from transformers import LlamaConfig

    hf = LlamaConfig(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        max_position_embeddings=config.max_position_embeddings,
        rms_norm_eps=config.rms_norm_eps,
        initializer_range=config.initializer_range,
        tie_word_embeddings=config.tie_word_embeddings,
        hidden_act="silu",
        attention_bias=False,
        mlp_bias=False,
        bos_token_id=config.bos_token_id,
        eos_token_id=config.eos_token_id,
        pad_token_id=config.pad_token_id,
    )
    # transformers 5 trzyma parametry RoPE w rope_parameters, starsze wersje w rope_theta
    if getattr(hf, "rope_parameters", None) is not None:
        hf.rope_parameters = {"rope_type": "default", "rope_theta": config.rope_theta}
    else:
        hf.rope_theta = config.rope_theta
    return hf


def to_hf_llama(model: BabyLlamaForCausalLM):
    """Kopiuje wagi do `transformers.LlamaForCausalLM` (te same nazwy warstw, bez konwersji)."""
    from transformers import LlamaForCausalLM

    hf = LlamaForCausalLM(hf_llama_config(model.config))
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    missing, unexpected = hf.load_state_dict(state, strict=False)
    missing = [k for k in missing if not (model.config.tie_word_embeddings and k == "lm_head.weight")]
    if missing or unexpected:
        raise RuntimeError(f"Niezgodne wagi. Brakujące: {missing}, nadmiarowe: {unexpected}")
    if model.config.tie_word_embeddings:
        hf.tie_weights()
    return hf.to(next(model.parameters()).device).eval()


def export_hf(model: BabyLlamaForCausalLM, tokenizer, directory: str | Path) -> Path:
    """Zapis w formacie Hugging Face Llama: do generate(), eksportu do OpenVINO i wysłania na Hub."""
    directory = Path(directory)
    hf = to_hf_llama(model).to("cpu")
    hf.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    (directory / "README.md").write_text(
        "# BabyLLaMA\n\nMały model w architekturze LLaMA wytrenowany od zera na kodzie Pythona "
        "(huggingface-course/codeparrot-ds-train).\n\n```json\n"
        + json.dumps({k: v for k, v in vars(model.config).items()}, indent=2) + "\n```\n",
        encoding="utf-8",
    )
    return directory
