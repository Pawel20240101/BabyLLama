"""Konfiguracja modelu BabyLLaMA i gotowe rozmiary dopasowane do sprzętu."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path


@dataclass
class BabyLlamaConfig:
    vocab_size: int = 16_000
    hidden_size: int = 512
    intermediate_size: int = 1376          # SwiGLU: ok. 8/3 * hidden_size
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 2           # GQA: 4 głowice zapytań na 1 parę klucz-wartość
    max_position_embeddings: int = 512     # długość kontekstu
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True       # wspólne wagi wejścia i wyjścia - mniej parametrów
    attention_dropout: float = 0.0
    bos_token_id: int | None = None
    eos_token_id: int | None = None
    pad_token_id: int | None = None

    def __post_init__(self):
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size musi być podzielne przez num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads musi być podzielne przez num_key_value_heads")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def save(self, directory: str | Path) -> None:
        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / "babyllama_config.json").write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "BabyLlamaConfig":
        return cls(**json.loads((Path(directory) / "babyllama_config.json").read_text(encoding="utf-8")))


# Rozmiary dobrane do czasu treningu na danym sprzęcie (liczby parametrów dla słownika 16 tys.):
PRESETS: dict[str, BabyLlamaConfig] = {
    # ~6 mln - szybki test na CPU (minuty)
    "tiny": BabyLlamaConfig(hidden_size=256, intermediate_size=688, num_hidden_layers=4,
                            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256),
    # ~30 mln - Intel Arc (trening na noc)
    "small": BabyLlamaConfig(),
    # ~88 mln - NVIDIA RTX 5060 Ti 16 GB
    "base": BabyLlamaConfig(hidden_size=768, intermediate_size=2048, num_hidden_layers=12,
                            num_attention_heads=12, num_key_value_heads=4, max_position_embeddings=1024),
    # ~117 mln - oryginalny rozmiar z kursu (słownik 32 tys., osobne wagi wyjścia)
    "course": BabyLlamaConfig(vocab_size=32_000, hidden_size=1024, intermediate_size=2048,
                              num_hidden_layers=6, num_attention_heads=16, num_key_value_heads=2,
                              max_position_embeddings=2048, tie_word_embeddings=False),
}

DEFAULT_PRESET = {"cpu": "tiny", "xpu": "small", "cuda": "base"}


def preset(name: str, **overrides) -> BabyLlamaConfig:
    return replace(PRESETS[name], **overrides)
