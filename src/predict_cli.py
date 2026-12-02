"""Predykcja poza Streamlit — ta sama funkcja co w aplikacji (`src/inference.py`).

Uruchamiaj z katalogu głównego projektu:

  # klasa + punktacja + logity dla dowolnych PNG/JPEG
  python -m src.predict_cli obraz test_images/plytka_krwi_1.png test_images/limfocyt_1.png
  python -m src.predict_cli obraz moje.png --model finetuned --json

  # zapis obrazu z BloodMNIST Test jako PNG (do porównania w notebooku na tym samym pliku)
  python -m src.predict_cli eksport-png --indeks 0 --out porownanie_0.png

  # porównanie z logitami policzonymi na Kaggle (outputs/logits/*.npz, zbiór blood_test)
  python -m src.predict_cli kaggle --model C_partial_freeze --ile 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .inference import (
    BLOODMNIST_NPZ, CLASS_LABELS_PL, MODEL_SPECS, ROOT, ModelUnavailable, array_to_png_bytes,
    find_kaggle_logits, load_bloodmnist_test, load_model, open_image, predict_files, predict_logits,
    resize_for_model, resolve_device, softmax, top_k,
)


def cmd_obraz(args) -> int:
    names, logits, errors = predict_files(args.model, args.pliki, device=args.device, batch_size=args.batch)
    rows = []
    for name, lg in zip(names, logits):
        probs = softmax(lg)
        rows.append({
            "plik": name,
            "klasa": CLASS_LABELS_PL[int(lg.argmax())],
            "punktacja_modelu": round(float(probs.max()), 6),
            "top3": [(CLASS_LABELS_PL[i], round(p, 6)) for i, p in top_k(probs, 3)],
            "logity": [round(float(v), 6) for v in lg],
        })
    if args.json:
        print(json.dumps({"model": args.model, "wyniki": rows,
                          "bledy": [{"plik": n, "blad": e} for n, e in errors]}, ensure_ascii=False, indent=2))
    else:
        for r in rows:
            print(f"{r['plik']}: {r['klasa']}  (punktacja modelu {r['punktacja_modelu']:.4f})")
            print("   logity: " + " ".join(f"{v:+.4f}" for v in r["logity"]))
        for n, e in errors:
            print(f"BŁĄD {n}: {e}", file=sys.stderr)
    return 1 if errors and not rows else 0


def cmd_eksport(args) -> int:
    images, labels = load_bloodmnist_test()
    out = Path(args.out)
    out.write_bytes(array_to_png_bytes(images[args.indeks]))
    print(f"Zapisano {out} (BloodMNIST test[{args.indeks}], etykieta: {CLASS_LABELS_PL[labels[args.indeks]]})")
    return 0


def cmd_kaggle(args) -> int:
    spec = MODEL_SPECS[args.model]
    if not BLOODMNIST_NPZ.is_file():
        print(f"Brak {BLOODMNIST_NPZ.relative_to(ROOT)}", file=sys.stderr)
        return 2
    images, labels = load_bloodmnist_test()
    ref_path = find_kaggle_logits(spec, len(labels))
    if ref_path is None:
        print(f"Brak logitów z Kaggle dla modelu {args.model} w outputs/logits/", file=sys.stderr)
        return 2
    with np.load(ref_path) as z:
        ref = z["blood_test"]

    idx = np.random.default_rng(args.seed).choice(len(labels), size=min(args.ile, len(labels)), replace=False)
    idx.sort()
    loaded = load_model(spec, resolve_device(args.device))
    # Ta sama ścieżka co w aplikacji: npz → PNG (bezstratnie) → open_image → resize → tensor
    resized = [resize_for_model(spec, open_image(array_to_png_bytes(images[i]))) for i in idx]
    local = predict_logits(loaded, resized, batch_size=args.batch)
    kag = ref[idx]

    diff = np.abs(local - kag)
    same_cls = local.argmax(1) == kag.argmax(1)
    print(f"Model: {spec.label}  |  urządzenie: {loaded.device}  |  referencja: {ref_path.relative_to(ROOT)}")
    print(f"Obrazy BloodMNIST test: {len(idx)}")
    print(f"max |Δ logitów|      = {diff.max():.5f}")
    print(f"średnie |Δ logitów|  = {diff.mean():.6f}")
    print(f"zgodność klas        = {same_cls.sum()}/{len(idx)}")
    print(f"trafność lokalnie    = {(local.argmax(1) == labels[idx]).mean():.4f}  "
          f"(Kaggle na tych samych: {(kag.argmax(1) == labels[idx]).mean():.4f})")
    print("Uwaga: Kaggle liczył logity na GPU T4 w float16 (AMP), więc różnice rzędu 1e-2 są normalne.")
    if not same_cls.all():
        for i in np.flatnonzero(~same_cls):
            print(f"  różna klasa: test[{idx[i]}] lokalnie={CLASS_LABELS_PL[local[i].argmax()]} "
                  f"Kaggle={CLASS_LABELS_PL[kag[i].argmax()]}  logity Kaggle top2="
                  f"{np.sort(kag[i])[-2:].round(3).tolist()}")
    ok = same_cls.all() and diff.max() < args.tol
    print("WYNIK:", "ZGODNE" if ok else "SPRAWDŹ RÓŻNICE")
    return 0 if ok else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="C_partial_freeze", choices=list(MODEL_SPECS))
    parser.add_argument("--device", default="cpu", choices=["cpu", "auto"],
                        help="cpu (domyślnie, najlepsza powtarzalność) albo auto (MPS/CUDA, jeśli są)")
    parser.add_argument("--batch", type=int, default=8)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("obraz", help="predykcja dla plików PNG/JPEG")
    p.add_argument("pliki", nargs="+")
    p.add_argument("--json", action="store_true", help="wynik w formacie JSON")
    p.set_defaults(func=cmd_obraz)

    p = sub.add_parser("eksport-png", help="zapisz obraz z BloodMNIST Test jako PNG")
    p.add_argument("--indeks", type=int, default=0)
    p.add_argument("--out", default="bloodmnist_test_0.png")
    p.set_defaults(func=cmd_eksport)

    p = sub.add_parser("kaggle", help="porównaj logity z zapisanymi na Kaggle (blood_test)")
    p.add_argument("--ile", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tol", type=float, default=0.05, help="dopuszczalne max |Δ logitów| (AMP fp16 na Kaggle)")
    p.set_defaults(func=cmd_kaggle)

    # --model/--device/--batch działają też po podkomendzie
    for action in list(parser._actions):
        if action.dest in ("model", "device", "batch"):
            for sp in sub.choices.values():
                sp.add_argument(*action.option_strings, dest=action.dest, default=argparse.SUPPRESS,
                                choices=action.choices, type=action.type, help=action.help)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ModelUnavailable as exc:
        print(f"Model niedostępny: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
