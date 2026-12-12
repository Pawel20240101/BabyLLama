"""Dane: kod Pythona z codeparrot, własny tokenizer BPE i pakowanie w równe kawałki.

Zmiany względem wersji z kursu:
  * własny tokenizer (16 tys. tokenów zamiast 32 tys. z open_llama) - wytrenowany na tym samym
    kodzie, więc lepiej go dzieli, a mniejszy słownik to dużo mniej parametrów w modelu;
  * pliki są łączone w jeden ciąg (z tokenem końca między nimi) i cięte na kawałki dokładnie
    o długości kontekstu - nic nie jest wyrzucane i nie ma paddingu. Wcześniej odrzucano każdy
    fragment krótszy niż kontekst, czyli większość plików.
"""

from __future__ import annotations

from pathlib import Path

TRAIN_DATASET = "huggingface-course/codeparrot-ds-train"
VALID_DATASET = "huggingface-course/codeparrot-ds-valid"


def load_code_datasets(train_split: str = "train[:2%]", valid_split: str = "validation[:20%]"):
    from datasets import load_dataset

    train = load_dataset(TRAIN_DATASET, split=train_split)
    valid = load_dataset(VALID_DATASET, split=valid_split)
    return train, valid


EOS = "<|endoftext|>"
PAD = "<|pad|>"


def get_tokenizer(train_ds, directory: str | Path, vocab_size: int = 16_000, sample_docs: int = 20_000):
    """Wczytuje tokenizer z dysku albo trenuje nowy na danych treningowych.

    BPE na bajtach (jak w GPT-2): każdy tekst da się zakodować, nie ma nieznanych znaków.
    Trenowany lokalnie bibliotekę `tokenizers` - nie wymaga pobierania niczego z Hugging Face.
    """
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    directory = Path(directory)
    if (directory / "tokenizer.json").exists():
        tok = AutoTokenizer.from_pretrained(directory)
    else:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

        n = min(sample_docs, len(train_ds))
        print(f"Trenuję tokenizer ({vocab_size} tokenów) na {n} plikach ...")

        def batches(size=1000):
            for i in range(0, n, size):
                yield train_ds[i:i + size]["content"]

        core = Tokenizer(models.BPE())
        core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        core.decoder = decoders.ByteLevel()
        core.post_processor = processors.ByteLevel(trim_offsets=False)
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=[EOS, PAD],
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
        core.train_from_iterator(batches(), trainer=trainer, length=n)
        tok = PreTrainedTokenizerFast(tokenizer_object=core, bos_token=EOS, eos_token=EOS,
                                      unk_token=EOS, pad_token=PAD)
        tok.save_pretrained(directory)
    tok.model_max_length = 10**9  # długie pliki tniemy sami - wyłącza ostrzeżenia
    return tok


def pack_dataset(ds, tokenizer, seq_len: int, num_proc: int | None = None):
    """Tokenizuje, łączy wszystkie pliki (EOS między nimi) i tnie na kawałki po seq_len tokenów."""
    eos = tokenizer.eos_token_id

    def tokenize(batch):
        ids = tokenizer(batch["content"], add_special_tokens=False)["input_ids"]
        return {"ids": [x + [eos] for x in ids]}

    def group(batch):
        flat = [t for seq in batch["ids"] for t in seq]
        n = len(flat) // seq_len * seq_len  # resztę z końca paczki pomijamy (ułamek procenta)
        return {"input_ids": [flat[i:i + seq_len] for i in range(0, n, seq_len)]}

    tokenized = ds.map(tokenize, batched=True, remove_columns=ds.column_names,
                       num_proc=num_proc, desc="Tokenizacja")
    packed = tokenized.map(group, batched=True, batch_size=1000, remove_columns=["ids"],
                           num_proc=num_proc, desc=f"Pakowanie po {seq_len}")
    packed.set_format("torch")
    return packed
