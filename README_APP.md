# Klasyfikator komórek krwi — aplikacja Streamlit

> **Aplikacja edukacyjna, nie narzędzie diagnostyczne.** Model rozpoznaje tylko 8 klas
> z BloodMNIST i oczekuje kadru z **pojedynczą komórką**. Nie wykrywa komórek na zdjęciu całego rozmazu.

## Struktura plików

```
projekt_BloodMNST/
├── app.py                      ← aplikacja Streamlit (UI)
├── app_poprzedni.py            ← kopia poprzedniej wersji app.py
├── requirements.txt
├── .streamlit/config.toml      ← limit 10 MB na plik
├── src/
│   ├── inference.py            ← WSPÓLNA logika: modele, preprocessing, predykcja, kalibracja, Grad-CAM
│   ├── predict_cli.py          ← predykcja z terminala + porównanie z logitami z Kaggle
│   └── strong_model.py         ← architektura ConvNeXt-Tiny i CLASS_NAMES (bez zmian)
├── models/                     ← TU wkładasz pliki .pth (i opcjonalnie *.calibration.json)
│   ├── convnext_ft_v2_C_partial_freeze.pth
│   ├── best_convnext_finetuned.pth
│   ├── best_convnext_tiny_224.pth
│   └── best_model_v2_128.pth
├── outputs/calibration/        ← pliki *.calibration.json z Kaggle (też są tu szukane)
└── data/bloodmnist_128.npz     ← opcjonalnie: tryb „Przykłady z BloodMNIST Test”
```

### Gdzie włożyć pliki

| Plik | Miejsce | Wymagany? |
|---|---|---|
| `convnext_ft_v2_C_partial_freeze.pth` | `models/` | tak, dla modelu „ConvNeXt-Tiny — C_partial_freeze” |
| `convnext_ft_v2_C_partial_freeze.calibration.json` | `models/` **albo** `outputs/calibration/` | nie (aplikacja najpierw szuka w `models/`) |
| `bloodmnist_128.npz` | `data/` | nie (bez niego tryb przykładów jest ukryty) |

Nazwa JSON musi być `<nazwa pliku .pth bez rozszerzenia>.calibration.json`. Aplikacja używa go tylko wtedy,
gdy zgadzają się: nazwa checkpointu, **SHA-256 wag**, kolejność klas i rozmiar wejścia (224).
Jeżeli cokolwiek się nie zgadza, w panelu „Kalibracja” zobaczysz powód, a punktacja będzie liczona bez temperatury.

Brak dowolnego pliku `.pth` nie blokuje aplikacji: model jest oznaczony „⚠️ niedostępny”, a po jego wybraniu
pojawia się komunikat i przycisk „Analizuj” jest nieaktywny. Pozostałe modele działają normalnie.

## Uruchomienie (macOS)

```bash
cd ~/Documents/studia_magisterka/uczenie_maszynowe_w_medycynie/projekt_BloodMNST
source .venv/bin/activate            # albo: python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Przeglądarka otworzy `http://localhost:8501`. Na Apple Silicon obliczenia idą domyślnie na GPU (MPS).
W „Ustawieniach obliczeń” można wymusić CPU. Jeśli MPS zgłosi błąd, aplikacja sama powtórzy obliczenia na CPU.
Grad-CAM jest zawsze liczony na CPU.

## Jak używać

1. **Model**: wybierz go w panelu po lewej. Opcjonalnie włącz „Porównaj z drugim modelem”.
2. **Zdjęcia**: przeciągnij jedno lub kilka zdjęć PNG/JPEG (maks. 50 plików, po 10 MB i 40 MPix).
   Możesz też wybrać „Przykłady z BloodMNIST Test”, np. płytki krwi i limfocyty z prawdziwą etykietą.
3. Kliknij **Analizuj**. Zdjęcia idą przez model w batchach, a pasek pokazuje postęp.
4. **Wyniki**: zobaczysz kartę dla każdego zdjęcia, tabelę zbiorczą, eksport CSV i opcjonalny Grad-CAM dla jednego zdjęcia.

Wyniki są przechowywane w sesji. Przełączanie kalibracji i filtrów, rozwijanie szczegółów oraz Grad-CAM
**nie uruchamiają analizy od nowa**. Ponowna analiza jest potrzebna tylko po zmianie zdjęć lub modelu
(aplikacja wtedy o tym informuje).

### Jak czytać wynik

* **Punktacja modelu** = Softmax przewidzianej klasy. To **nie** jest dokładność ani pewność diagnozy.
  Model może się mylić przy punktacji 99%, szczególnie na zdjęciach z innego mikroskopu lub barwienia.
* Model zawsze wybiera jedną z 8 klas, nawet dla zdjęcia, które nie przedstawia komórki krwi.
* „Zgodne/niezgodne z etykietą” pojawia się **tylko** w trybie przykładów z BloodMNIST, gdzie etykieta jest znana.
* **Rozbieżność modeli** oznacza tylko, że modele wskazały różne klasy. Nie wiadomo z niej, który ma rację.

### Kalibracja i próg (opcje, domyślnie wyłączone)

* *Kalibracja temperaturą* przelicza punktację jako `softmax(logity / T)`. Nie zmienia klasy.
  Dla C_partial_freeze `T = 0,695` dopasowano na `blood_val_A` i `raabin_val_A`.
* *Eksperymentalny próg odmowy* (`τ = 0,30`) dobrano na `blood_val_B` i `raabin_val_B`, czyli na zdjęciach
  pojedynczych komórek z BloodMNIST i Raabin-WBC. **Nie jest** zabezpieczeniem przed zdjęciami z internetu.
  Na Raabin TestB przy tym progu model przyjął ~100% zdjęć, a ~12% przyjętych było błędnych
  (`outputs/metrics/final_comparison.csv`).

## Zgodność z notebookiem Kaggle

`src/inference.py` odtwarza preprocessing ewaluacyjny `EVAL_TFM` z `kaggle/bloodcells_eval_calibration_kaggle.ipynb`:

```
ImageOps.exif_transpose(img).convert("RGB")
Resize((224, 224), interpolation=BICUBIC)
ToTensor()
Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
```

Nie ma kadrowania ani augmentacji. Checkpoint jest wczytywany jak w notebooku:
`torch.load(..., weights_only=True)` → `ckpt["model_state_dict"]` → `convnext_tiny(weights=None)` z `Linear(768, 8)`
→ `load_state_dict(strict=True)` → `model.eval()`, a predykcja działa w `torch.inference_mode()`.
Metadane `class_names`, `num_classes` i `input_size` z checkpointu są sprawdzane. Zamrożenie warstw w C_partial_freeze
dotyczyło tylko treningu, więc architektura jest identyczna jak w pozostałych ConvNeXt.

### Porównanie z poziomu terminala

```bash
# klasa, punktacja i logity dla dowolnych plików
python -m src.predict_cli obraz test_images/plytka_krwi_1.png --model C_partial_freeze
python -m src.predict_cli obraz moje.png --json

# porównanie z logitami zapisanymi na Kaggle (outputs/logits/*.npz, zbiór blood_test)
python -m src.predict_cli kaggle --model C_partial_freeze --ile 300

# wyeksportuj obraz z BloodMNIST Test jako PNG, żeby przepuścić TEN SAM plik w notebooku
python -m src.predict_cli eksport-png --indeks 0 --out porownanie_0.png
```

Ten sam PNG w notebooku (po sekcji 4c, gdzie istnieją `load_model`, `EVAL_TFM` i `load_rgb`):

```python
m, _ = load_model(NEW_MODELS["new_C_partial_freeze"], torch.device("cpu"))
with torch.inference_mode():
    lg = m(EVAL_TFM(load_rgb("porownanie_0.png")).unsqueeze(0))[0]
print(CLASS_NAMES[int(lg.argmax())], [round(float(v), 4) for v in lg])
```

Porównaj klasę i logity z wynikiem `python -m src.predict_cli obraz porownanie_0.png`. Na tym samym urządzeniu
(CPU, float32) różnice powinny być rzędu 1e-5. Względem logitów z Kaggle (GPU T4, AMP float16)
różnice do ~1e-2 są normalne.

## Checklista testów

| # | Test | Jak | Oczekiwany wynik |
|---|---|---|---|
| 1 | Jedno zdjęcie | wgraj `test_images/plytka_krwi_1.png` → Analizuj | 1 karta: „Płytka krwi”, punktacja modelu ~96% |
| 2 | Kilka zdjęć | wgraj 5–10 plików z `test_images/` → Analizuj | pasek postępu, karty dla każdego, tabela zbiorcza, przycisk „Pobierz CSV” |
| 3 | Uszkodzony plik | dodaj np. plik `.png` z losową treścią (`head -c 500 /dev/urandom > zly.png`) | czerwona tabela z nazwą pliku i błędem; reszta przeanalizowana |
| 4 | Brak checkpointu | tymczasowo przenieś `models/convnext_ft_v2_C_partial_freeze.pth` poza `models/` | model oznaczony „⚠️ niedostępny”, komunikat, „Analizuj” nieaktywny; inne modele działają |
| 5 | Ten sam PNG co w notebooku | `eksport-png` → notebook + `predict_cli obraz` (sekcja wyżej) | ta sama klasa, logity zgodne do ~1e-5 (CPU) |
| 6 | Zgodność z Kaggle | `python -m src.predict_cli kaggle --ile 300` | `WYNIK: ZGODNE` |
| 7 | Porównanie modeli | włącz „Porównaj z drugim modelem” → Analizuj | dwie predykcje na kartę, licznik rozbieżności |
| 8 | Brak przeliczania | po analizie przełącz kalibrację lub rozwiń szczegóły, Grad-CAM | brak paska postępu analizy, natychmiastowa odpowiedź |
| 9 | Kalibracja | zmień jeden bajt w kopii JSON (np. `checkpoint_sha256`) | panel „Kalibracja” pokazuje powód i nie używa T ani τ |

## Znane ograniczenia

* **CNN v2** z poprzedniego `app.py` jest niedostępny: kod importował `src/model.py` (`BloodCNNv2`) i `src/dataset.py`,
  których nie ma w projekcie. Plik wag `best_model_v2_128.pth` istnieje, ale architektury nie da się bezpiecznie
  odgadnąć. Wystarczy przywrócić `src/model.py` z klasą `BloodCNNv2`, a model sam stanie się dostępny
  (preprocessing jak dotąd: BILINEAR 128 px, bez normalizacji).
