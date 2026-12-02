"""Niezalezna ewaluacja ConvNeXt-Tiny BloodMNIST na Raabin-WBC (bez treningu).

Uruchom z katalogu glownego projektu:
    python -m src.evaluate_raabin
    python -m src.evaluate_raabin --split TestA --batch 16
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .strong_model import CLASS_NAMES, load_checkpoint
from .strong_data import ROOT, transform

# Etykiety modelu w kolejnosci z treningu BloodMNIST:
LABEL_TO_ID = {
    'basophil': 0,
    'eosinophil': 1,
    'lymphocyte': 4,
    'monocyte': 5,
    'neutrophil': 6,
}
VALID_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


class RaabinDataset(Dataset):
    def __init__(self, entries, tfm):
        self.entries = entries
        self.tfm = tfm

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        path, label = self.entries[i]
        try:
            with Image.open(path) as im:
                x = self.tfm(im.convert('RGB'))
        except (OSError, ValueError, UnidentifiedImageError) as exc:
            raise RuntimeError(f'Nie mozna odczytac: {path}') from exc
        return x, label, str(path)


def gather(split_path):
    items = []
    ignored = Counter()
    for path in sorted(split_path.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in VALID_EXTS:
            continue
        label_name = path.parent.name.strip().lower()
        if label_name not in LABEL_TO_ID:
            ignored[label_name] += 1
            continue
        items.append((path, LABEL_TO_ID[label_name]))
    return items, ignored


def evaluate(name, split_path, model, device, batch_size, input_size, workers, out_root):
    entries, ignored = gather(split_path)
    if not entries:
        print(f'[{name}] Brak oznaczonych obrazow — pomijam: {split_path}')
        return

    present = sorted(set(y for _, y in entries))
    print(f'\n=== {name}: {len(entries)} obrazow ===')
    print('Klasy rzeczywiste:', ', '.join(f'{CLASS_NAMES[k]}: {sum(y == k for _, y in entries)}' for k in present))
    if ignored:
        print('Pominiete nierozpoznane foldery:', dict(ignored))

    loader = DataLoader(RaabinDataset(entries, transform(train=False, size=input_size)),
                        batch_size=batch_size, shuffle=False, num_workers=workers)
    y_true, y_pred, row_results = [], [], []
    model.eval()
    with torch.inference_mode():
        for x, y, paths in loader:
            logits = model(x.to(device))
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            predictions = probs.argmax(axis=1)
            for path, actual, prediction, p in zip(paths, y.tolist(), predictions.tolist(), probs):
                y_true.append(actual)
                y_pred.append(prediction)
                row_results.append({
                    'path': str(Path(path).relative_to(ROOT)),
                    'true_id': actual,
                    'true_class': CLASS_NAMES[actual],
                    'pred_id': prediction,
                    'pred_class': CLASS_NAMES[prediction],
                    'confidence': round(float(p[prediction]), 6),
                    'correct': int(actual == prediction),
                })

    accuracy = accuracy_score(y_true, y_pred)
    # Za pomylki na pozaklasowe (2,3,7) tez nalezy karac — nie filtrujemy predykcji!
    recall_by_class = [sum(a == k and b == k for a, b in zip(y_true, y_pred)) /
                       sum(a == k for a in y_true) for k in present]
    balanced = float(np.mean(recall_by_class))
    macro_f1 = f1_score(y_true, y_pred, labels=present, average='macro', zero_division=0)
    out_of_scope = sum(p not in LABEL_TO_ID.values() for p in y_pred)
    errors = sum(a != b for a, b in zip(y_true, y_pred))

    destination = out_root / name
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / 'predictions.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(row_results[0]))
        writer.writeheader()
        writer.writerows(row_results)
    with (destination / 'errors.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(row_results[0]))
        writer.writeheader()
        writer.writerows(r for r in row_results if not r['correct'])

    cm = confusion_matrix(y_true, y_pred, labels=list(range(8)))
    np.savetxt(destination / 'confusion_matrix.csv', cm, delimiter=',', fmt='%d')
    report = classification_report(y_true, y_pred, labels=list(range(8)),
                                   target_names=CLASS_NAMES, zero_division=0)
    summary = {
        'split': name,
        'n_images': len(entries),
        'correct': len(entries) - errors,
        'errors': errors,
        'accuracy': float(accuracy),
        'balanced_accuracy_present_classes': balanced,
        'macro_f1_present_classes': float(macro_f1),
        'out_of_five_class_predictions': out_of_scope,
        'classes_in_ground_truth': [CLASS_NAMES[k] for k in present],
        'checkpoint': str(ROOT / 'models' / 'best_convnext_tiny_224.pth'),
    }
    (destination / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    (destination / 'classification_report.txt').write_text(report, encoding='utf-8')
    print(f'Accuracy: {accuracy:.2%} | Balanced Accuracy: {balanced:.2%} | Macro-F1: {macro_f1:.4f}')
    print(f'Bledy: {errors}/{len(entries)} | Predykcje spoza 5 klas: {out_of_scope}')
    print('Macierz pomylek (8x8, kolejnosc CLASS_NAMES):\n', cm)
    print('Zapisano wyniki do:', destination)


def main():
    parser = argparse.ArgumentParser(description='Test zewnetrzny Raabin-WBC dla ConvNeXt BloodMNIST')
    parser.add_argument('--root', type=Path, default=ROOT / 'data' / 'raabin_wbc')
    parser.add_argument('--model', type=Path, default=ROOT / 'models' / 'best_convnext_tiny_224.pth')
    parser.add_argument('--split', choices=['TestA', 'TestB', 'all'], default='all')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda', 'auto'], default='auto')
    args = parser.parse_args()

    if not args.root.is_dir():
        parser.error(f'Brak folderu Raabin-WBC: {args.root}')
    if not args.model.is_file():
        parser.error(f'Brak wag modelu: {args.model}')

    if args.device == 'auto':
        device = torch.device('mps' if torch.backends.mps.is_available() else
                              'cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    model, checkpoint = load_checkpoint(args.model, device=device)
    input_size = int(checkpoint.get('input_size', 224))
    print(f'Model: {args.model.name}; device={device}; wejscie={input_size}x{input_size}')
    output = ROOT / 'results' / 'raabin_wbc'
    splits = {'TestA': args.root / 'TestA', 'TestB': args.root / 'TestB'}
    for key, path in splits.items():
        if args.split not in ('all', key):
            continue
        if not path.is_dir():
            print(f'Nie znaleziono splitu {key}: {path}')
            continue
        evaluate(key, path, model, device, args.batch, input_size, args.workers, output)
    print('\nWazne: to test przenoszenia miedzy datasetami, nie miara przydatnosci klinicznej.')


if __name__ == '__main__':
    main()
