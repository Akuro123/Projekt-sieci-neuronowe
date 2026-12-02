"""Pokaz losowych obrazow z BloodMNIST Test i predykcji ConvNeXt-Tiny.

Uruchom z katalogu glownego projektu:
 python -m src.test_komorek --klasa 7 --ile 12
 python -m src.test_komorek --klasa all --ile 16
"""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode

# Ten plik moze lezec w folderze src/; import dziala z komenda python -m src.test_komorek
from .strong_model import create_model, CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Pokazowe przewidywanie komorek ze zbioru TEST")
    parser.add_argument("--klasa", default="7", help="0-7 albo all; 7 = plytka krwi")
    parser.add_argument("--ile", type=int, default=12, help="Liczba losowanych zdjec")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="models/best_convnext_finetuned.pth", help="Sciezka do pliku .pth")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()

    if args.ile <= 0 or args.ile > 100:
        parser.error("--ile musi byc z przedzialu 1-100")
    if args.klasa.lower() == "all":
        class_idx = None
    else:
        try:
            class_idx = int(args.klasa)
        except ValueError:
            parser.error("--klasa musi byc 0-7 albo all")
        if not 0 <= class_idx < len(CLASS_NAMES):
            parser.error("--klasa musi byc 0-7 albo all")

    npz_path = ROOT / "data" / "bloodmnist_128.npz"
    model_path = Path(args.model).expanduser()
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    if not npz_path.is_file():
        sys.exit(f"Brak danych: {npz_path}")
    if not model_path.is_file():
        sys.exit(f"Brak modelu: {model_path}\nPobierz checkpoint z Kaggle do folderu models/.")

    with np.load(npz_path) as data:
        images = data["test_images"].copy()
        labels = data["test_labels"].reshape(-1).astype(int).copy()

    candidates = np.arange(len(labels)) if class_idx is None else np.flatnonzero(labels == class_idx)
    if not len(candidates):
        sys.exit("Nie znaleziono obrazow wybranej klasy w zbiorze testowym.")
    rng = np.random.default_rng(args.seed)
    indices = rng.choice(candidates, size=min(args.ile, len(candidates)), replace=False)

    try:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(model_path, map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    input_size = int(checkpoint.get("input_size", 224)) if isinstance(checkpoint, dict) else 224
    model = create_model(pretrained=False)
    model.load_state_dict(state, strict=True)
    device = torch.device(args.device)
    model.to(device).eval()

    tfm = transforms.Compose([
        transforms.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    pil_images = [Image.fromarray(images[i]).convert("RGB") for i in indices]
    inputs = torch.stack([tfm(img) for img in pil_images]).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(inputs), dim=1).cpu().numpy()

    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = predictions == labels[indices]

    print(f"Model: {model_path.name}")
    print(f"Podzial: BloodMNIST TEST | wylosowano: {len(indices)} | poprawne: {int(correct.sum())}/{len(indices)}")
    print("Wynik Softmax nie jest skalibrowanym prawdopodobienstwem.")
    print("-" * 80)
    rows = []
    for i, true, pred, conf, ok in zip(indices, labels[indices], predictions, confidence, correct):
        row = {
            "test_index": int(i),
            "true_class": CLASS_NAMES[int(true)],
            "predicted_class": CLASS_NAMES[int(pred)],
            "softmax_percent": round(float(conf) * 100, 2),
            "correct": bool(ok),
        }
        rows.append(row)
        print(f"{str(row['test_index']).rjust(4)} | prawda: {row['true_class']:<24} | pred: {row['predicted_class']:<24} | {row['softmax_percent']:5.2f}% | {'OK' if ok else 'BLAD'}")

    output_dir = ROOT / "results" / "demo_komorki"
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = args.klasa.lower()
    csv_path = output_dir / f"predykcje_{suffix}.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    cols = min(4, len(indices))
    nrows = (len(indices) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(4 * cols, 4.25 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for k, (ax, image, row) in enumerate(zip(axes.flat, pil_images, rows)):
        ax.imshow(image)
        ax.set_title(
            f"Prawda: {row['true_class']}\n"
            f"Model: {row['predicted_class']} ({row['softmax_percent']:.1f}%)\n"
            f"{'OK' if row['correct'] else 'BLAD'} | test idx {row['test_index']}",
            fontsize=9,
            color="forestgreen" if row["correct"] else "crimson",
        )
    fig.suptitle(f"BloodMNIST TEST | {model_path.name} | {int(correct.sum())}/{len(indices)} poprawnych", fontsize=12)
    fig.tight_layout()
    png_path = output_dir / f"podglad_{suffix}.png"
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPodglad: {png_path}\nTabela:  {csv_path}")
    print("Uwaga: to demonstracja na probce, nie pelna ocena skutecznosci.")


if __name__ == "__main__":
    main()
