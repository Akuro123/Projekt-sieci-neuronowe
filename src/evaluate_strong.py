"""Ocena modelu na val lub test; nie uruchamia treningu."""
import argparse
import json
import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from .strong_model import CLASS_NAMES, load_checkpoint, get_device
from .strong_data import loaders, ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=['val','test'], default='val')
    p.add_argument('--batch', type=int, default=8)
    args = p.parse_args()
    path = ROOT/'models'/'best_convnext_tiny_224.pth'
    if not path.exists():
        raise FileNotFoundError(f'Brak {path}; najpierw uruchom trening.')
    device = get_device()
    model, checkpoint = load_checkpoint(path, device)
    input_size = checkpoint.get('input_size', 224)
    data_size = checkpoint.get('data_size', 128)
    loader = loaders(data_size, input_size, args.batch)[args.split]
    actual, predicted, confidences = [], [], []
    with torch.inference_mode():
        for x, y in loader:
            probs = model(x.to(device)).softmax(1).cpu()
            actual.extend(y.numpy().tolist())
            predicted.extend(probs.argmax(1).numpy().tolist())
            confidences.extend(probs.max(1).values.numpy().tolist())
    accuracy = accuracy_score(actual, predicted)
    f1 = f1_score(actual, predicted, average='macro', labels=list(range(8)), zero_division=0)
    balanced = balanced_accuracy_score(actual, predicted)
    print(f'{args.split}: accuracy={accuracy:.4%}, macro F1={f1:.4%}, balanced_acc={balanced:.4%}')
    print(classification_report(actual, predicted, labels=list(range(8)),
                                target_names=CLASS_NAMES, zero_division=0))
    cm = confusion_matrix(actual, predicted, labels=list(range(8)))
    print('Macierz pomylek:')
    print(cm)
    wrong = [(i, actual[i], predicted[i], round(confidences[i], 4))
             for i in range(len(actual)) if actual[i] != predicted[i]]
    print(f'Bledow: {len(wrong)} / {len(actual)}, pierwszych 12 (indeks, prawda, predykcja, softmax):')
    print(wrong[:12])
    outdir = ROOT/'results'/'convnext_tiny'
    outdir.mkdir(parents=True, exist_ok=True)
    np.save(outdir/f'confusion_{args.split}.npy', cm)
    with (outdir/f'metrics_{args.split}.json').open('w') as f:
        json.dump({'split':args.split, 'accuracy':accuracy, 'macro_f1':f1,
                   'balanced_accuracy':balanced, 'incorrect':len(wrong),
                   'samples':len(actual)}, f, indent=2)


if __name__ == '__main__':
    main()
