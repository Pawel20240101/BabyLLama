"""Testy modelu. Uruchomienie: python -m pytest tests -q

Najważniejszy test: BabyLLaMA daje te same logity co oryginalny LlamaForCausalLM
z biblioteki transformers przy tych samych wagach - to dowód, że implementacja od zera
(RoPE, GQA, RMSNorm, SwiGLU, maska) jest poprawna.
"""

import pytest
import torch

from babyllama.config import preset
from babyllama.model import BabyLlamaForCausalLM, to_hf_llama


@pytest.fixture(params=[True, False], ids=["tied", "untied"])
def model(request):
    torch.manual_seed(0)
    cfg = preset("tiny", vocab_size=500, num_hidden_layers=2, tie_word_embeddings=request.param)
    return BabyLlamaForCausalLM(cfg).eval()


def test_shapes_and_loss(model):
    ids = torch.randint(0, 500, (2, 32))
    out = model(ids, labels=ids)
    assert out.logits.shape == (2, 32, 500)
    # Losowy model: strata bliska ln(500) ~ 6.2
    assert 5.5 < out.loss.item() < 7.0


def test_matches_hf_llama(model):
    hf = to_hf_llama(model)
    ids = torch.randint(0, 500, (2, 48))
    with torch.no_grad():
        ours = model(ids).logits
        theirs = hf(ids).logits.float()
    torch.testing.assert_close(ours, theirs, atol=1e-4, rtol=1e-4)


def test_padding_mask_matches_hf(model):
    hf = to_hf_llama(model)
    ids = torch.randint(0, 500, (2, 20))
    mask = torch.ones(2, 20, dtype=torch.long)
    mask[1, 14:] = 0  # drugi przykład krótszy - wypełnienie z prawej
    with torch.no_grad():
        ours = model(ids, attention_mask=mask).logits
        theirs = hf(ids, attention_mask=mask).logits.float()
    # Porównujemy tylko prawdziwe tokeny (wynik dla wypełnienia nie ma znaczenia).
    torch.testing.assert_close(ours[mask.bool()], theirs[mask.bool()], atol=1e-4, rtol=1e-4)


def test_padding_does_not_change_real_tokens(model):
    ids = torch.randint(0, 500, (1, 12))
    padded = torch.cat([ids, torch.zeros(1, 5, dtype=torch.long)], dim=1)
    mask = torch.cat([torch.ones(1, 12), torch.zeros(1, 5)], dim=1).long()
    with torch.no_grad():
        a = model(ids).logits
        b = model(padded, attention_mask=mask).logits[:, :12]
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_causality(model):
    """Zmiana późniejszego tokenu nie może wpływać na wcześniejsze pozycje."""
    ids = torch.randint(0, 500, (1, 16))
    changed = ids.clone()
    changed[0, 10] = (changed[0, 10] + 1) % 500
    with torch.no_grad():
        a, b = model(ids).logits, model(changed).logits
    torch.testing.assert_close(a[:, :10], b[:, :10])
    assert not torch.allclose(a[:, 10:], b[:, 10:])


def test_save_load_roundtrip(model, tmp_path):
    model.save(tmp_path)
    loaded = BabyLlamaForCausalLM.load(tmp_path).eval()
    ids = torch.randint(0, 500, (1, 10))
    with torch.no_grad():
        torch.testing.assert_close(model(ids).logits, loaded(ids).logits)
    if model.config.tie_word_embeddings:
        assert loaded.lm_head.weight is loaded.model.embed_tokens.weight


def test_parameter_counts():
    counts = {name: BabyLlamaForCausalLM(preset(name)).num_parameters() / 1e6
              for name in ("tiny", "small", "base")}
    assert 4 < counts["tiny"] < 8
    assert 25 < counts["small"] < 35
    assert 80 < counts["base"] < 95
