# BabyLLaMA – mały LLaMA od zera na CPU, Intel Arc i NVIDIA

Implementacja architektury LLaMA-2 od zera w PyTorch, trening na kodzie Pythona (codeparrot)
oraz dostrajanie LoRA gotowego modelu. Kod sam wybiera najszybsze dostępne urządzenie:

| urządzenie | PyTorch w `venv_uni` | domyślny model BabyLLaMA |
|---|---|---|
| NVIDIA RTX 5060 Ti 16 GB (zewnętrzna) | `torch 2.14.1+cu130` | `base`, ok. 88 mln parametrów |
| Intel Arc (Core Ultra 7 155H) | `torch 2.14.1+xpu` | `small`, ok. 30 mln |
| CPU | jedna z powyższych | `tiny`, ok. 7 mln |

Autor: **Paweł Żmudzki**

Projekt powstał z zadania domowego (3 zadania: inferencja Qwen3-0.6B, trening małego modelu LLaMA,
dostrajanie Qwen2.5-0.5B przez QLoRA). Dokumentacja tamtej wersji jest w folderze `DOC/`,
a oryginalne notebooki w `archiwum/`. Obecna wersja rozszerza zadanie 2 o trening na Intel Arc,
automatyczny wybór urządzenia i eksport do OpenVINO. Modele autora: https://huggingface.co/pawelzm

## Szybki start (po pobraniu z Git)

Wymagania: Windows 10/11, Python 3.11 (python.org), ok. 15 GB miejsca. Do GPU: sterownik Intel Arc
albo NVIDIA (dla CUDA 13: 580 lub nowszy). Działa też bez karty graficznej – na CPU.

```powershell
git clone <adres-repozytorium> BabyLama
cd BabyLama
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   # jednorazowo, jeśli PowerShell blokuje skrypty
.\instaluj_venv_uni.ps1          # środowisko + test urządzeń
.\aktywuj_venv_uni.ps1
python -m pytest tests -q        # sprawdzenie modelu
jupyter lab                      # otwórz BabyLLaMA.ipynb, kernel "venv_uni (Python 3.11)"
```

Zbiory danych i modele pobierają się z Hugging Face przy pierwszym uruchomieniu (bez logowania).
Wyniki trafiają do `artifacts/` i `artifacts_lora/` – nie są w repozytorium.
Żeby wysłać model na **swoje** konto Hugging Face, zobacz sekcję „Token Hugging Face” poniżej
i ustaw swój login w sekcji 9 notebooka.

## Zawartość

| | |
|---|---|
| `BabyLLaMA.ipynb` | trening BabyLLaMA od zera: wybór urządzenia → dane → trening → generowanie → OpenVINO → Hub |
| `LoRA_finetuning_ARC.ipynb` | dostrajanie LoRA (Qwen3, Alpaca) na Arc/CUDA/CPU, eksport do OpenVINO, wysyłka na Hub |
| `Qwen3-0.6B.ipynb` | proste pytania do gotowego modelu Qwen3-0.6B |
| `babyllama/` | kod: `model.py`, `config.py`, `data.py`, `train.py`, `generate.py`, `backend.py` (wybór urządzenia), `probe.py` (test urządzeń), `ov_export.py` (OpenVINO), `compat.py` |
| `tests/` | testy modelu, m.in. zgodność wyników z `transformers.LlamaForCausalLM` |
| `archiwum/` | oryginalne notebooki z zadania domowego i poprawiony notebook Unsloth dla CUDA |
| `DOC/` | dokumentacja wersji z zadania domowego (.docx, .pdf) |
| `model_ov/` | lokalnie: open_llama_3b_v2 w OpenVINO (6,5 GB) – **nie ma go w repozytorium**; odtworzenie: `optimum-cli export openvino --model openlm-research/open_llama_3b_v2 model_ov` |

## Środowisko `venv_uni`

PyTorch nie ma jednej wersji dla CUDA i Intel XPU, więc `venv_uni` zawiera dwie:
`venv_uni\Lib\site-packages` (CUDA + CPU, domyślna) i `venv_uni\torch_xpu` (Arc).
`babyllama.backend` testuje każdą w osobnym procesie i ładuje właściwą **przed** `import torch`.

```powershell
.\instaluj_venv_uni.ps1          # budowa od zera (ok. 10 GB, kilkanaście minut)
.\aktywuj_venv_uni.ps1           # aktywacja
.\dezaktywuj_venv_uni.ps1        # dezaktywacja
```

W VS Code / Jupyter wybierz kernel **venv_uni (Python 3.11)**.
Starszy sterownik NVIDIA (poniżej 580): `.\instaluj_venv_uni.ps1 -Cuda cu128` (wtedy torch 2.11.0).

## Uruchomienie

```powershell
python -m babyllama --probe-only                       # test urządzeń
python -m babyllama                                    # trening na najszybszym urządzeniu
python -m babyllama --device xpu --preset small --steps 3000
python -m pytest tests -q                              # testy modelu
```

Notebooki mają przełącznik szybkiego sprawdzenia całości (kilka minut, mały model, mało danych):
`$env:BABYLLAMA_QUICK="1"` przed uruchomieniem Jupytera.

## Wyniki (2026-12-12, Intel Arc; karta RTX była wtedy odłączona)

Test urządzeń: Arc ok. 4,0 TFLOPS FP32 / 4,4 TFLOPS BF16, CPU ok. 0,55 TFLOPS FP32.

| | wynik |
|---|---|
| BabyLLaMA `small` (30 mln) na Arc, BF16 | ok. 6 600 tok/s, czyli 2000 kroków (33 mln tokenów) w ok. 1,5 h |
| BabyLLaMA `small`, 60 kroków | strata 9,77 → 6,57 (w kursie po 10 krokach: 10,45, czyli brak nauki) |
| BabyLLaMA `small` w OpenVINO | CPU 275, Arc 230, NPU 76 tok/s |
| LoRA Qwen3-0.6B na Arc | ok. 6,6 s/krok (8 przykładów), szczyt 3 GB; 60 kroków w ok. 7 min |
| Qwen3-0.6B + LoRA w OpenVINO INT4 | CPU 50, Arc 43, NPU 21 tok/s (pierwszy token: Arc 69 ms) |

## Co poprawiono względem wersji z kursu

- **Model się nie uczył:** `warmup_steps=1000` przy 10 krokach – rozgrzewka to teraz 5% kroków.
- **Maska uwagi była ignorowana** (`attn_mask=None`) – teraz padding jest maskowany.
- **Błąd top-k w generowaniu** – generowanie przez `generate()` z Hugging Face (z KV cache).
- **Zgodność z Llama z Hugging Face:** te same nazwy warstw, test porównujący wyniki
  i eksport do formatu HF, OpenVINO i na Hub. Zastępuje niedziałającą rejestrację w `CONFIG_MAPPING`.
- **Drobne:** bez biasów w MLP, usunięte `print()` w atencji i podwójna klasa `Block`.
- **Dane:** pliki są łączone i cięte na równe kawałki; wcześniej odrzucano wszystko krótsze
  niż kontekst, czyli większość plików.
- **Tokenizer:** własny, 16 tys. tokenów, trenowany lokalnie (zamiast 32 tys. z open_llama),
  oraz wspólne wagi wejścia i wyjścia.
- **Rozmiar modelu** dobrany do sprzętu – 117 mln parametrów na Arc wymagałoby setek godzin treningu.

## Token Hugging Face – gdzie go wprowadzić

Token **nie jest potrzebny** do treningu ani do pobierania publicznych modeli i danych.
Potrzebny jest tylko do **wysyłania** modeli na Hub (sekcja 9 obu notebooków) i do modeli z ograniczonym
dostępem (np. `meta-llama/...`).

1. Utwórz token na https://huggingface.co/settings/tokens – typ **Write** (do wysyłania) albo **Read**.
2. Wprowadź go **w terminalu**, w aktywnym `venv_uni` (nie w kodzie ani w notebooku):
   ```powershell
   .\aktywuj_venv_uni.ps1
   hf auth login          # wklej token, gdy pojawi się pytanie; na pytanie o git credential: n
   hf auth whoami         # sprawdzenie
   ```
   Token zapisuje się poza projektem: `%USERPROFILE%\.cache\huggingface\token`.
3. Alternatywa tylko na jedną sesję PowerShell: `$env:HF_TOKEN = "hf_..."` przed `jupyter lab`.
4. W notebooku ustaw wtedy `WYSLIJ_NA_HUB = True` i swój login w `HF_REPO` / `HF_LOGIN`.

Nigdy nie wpisuj tokenu w komórce notebooka (`login(token="hf_...")`) – trafia wtedy do pliku `.ipynb`.
Wylogowanie: `hf auth logout`.

## Znane problemy

- **Token Hugging Face wygasł** (komunikat „User Access Token ... is expired”). Hub odrzuca wtedy nawet
  pobieranie publicznych modeli (błąd 401). Rozwiązanie: nowy token według sekcji powyżej albo
  `hf auth logout`. Tymczasowo: `$env:HF_HUB_DISABLE_IMPLICIT_TOKEN="1"`.
- **Triton na Windows** wymaga kompilatora C w PATH. Visual Studio Build Tools 2022 są zainstalowane,
  ale `cl` nie jest w PATH. Dlatego `LoRA_finetuning_ARC.ipynb` przełącza TRL na implementację
  PyTorch (`babyllama.compat`) – wynik ten sam, nieco wolniej.
- **NPU i bardzo małe modele:** BabyLLaMA `tiny` nie kompiluje się na NPU (błąd wtyczki OpenVINO
  2026.5: „Model references undeclared parameters”). `small` i Qwen3 działają.
- **CUDA nie była testowana na karcie** – RTX 5060 Ti była odłączona. Sprawdzone jest tylko to,
  że PyTorch CUDA się ładuje i poprawnie zgłasza brak karty. Po podłączeniu uruchom
  `python -m babyllama --probe-only`.

## Archiwum

`archiwum/`: `BabyLLaMA_CPU.ipynb`, `BabyLLaMA_GPU2.ipynb` (stara wersja kursowa),
`BabyLLaMA_XPU.ipynb`, `BabyLLaMA_OpenVINO_GPU.ipynb`, `Qwen2.5-0.5B_Base_QLoRA_Unsloth.ipynb`
(zadanie 3, wysyła model na konto `pawelzm` – zmień nazwę repozytorium na swoją; token ze zmiennej
`HUGGINGFACE_TOKEN`) oraz `Llama_3_1_8b_Unsloth_CUDA.ipynb` – notebook Unsloth z poprawkami:
- nowe API TRL (`SFTConfig`, `processing_class`),
- instalacja w osobnym środowisku i PyTorch cu128 dla kart RTX 50xx,
- `BitsAndBytesConfig` zamiast przestarzałego `load_in_4bit`,
- literówki.

## Licencja

Kod projektu jest udostępniony na licencji **MIT** (plik `LICENSE`) – można go swobodnie używać,
zmieniać i rozpowszechniać, także komercyjnie, pod warunkiem zachowania informacji o autorze i licencji.

Wyjątek: `archiwum/Llama_3_1_8b_Unsloth_CUDA.ipynb` i `archiwum/Qwen2.5-0.5B_Base_QLoRA_Unsloth.ipynb` są oparte na notebooku projektu
[Unsloth](https://github.com/unslothai/notebooks) i podlegają licencji tego projektu.
Modele i zbiory danych pobierane z Hugging Face (Qwen3, codeparrot, Alpaca, open_llama) mają własne licencje.
