"""Trening ConvNeXt Tiny: 2 epoki glowy, pozniej fine-tuning calej sieci."""
import argparse
import csv
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from .strong_model import create_model, get_device
from .strong_data import loaders, ROOT


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    if train:
        # Zamrozone parametry pozostaja niezmienione.
        pass
    total_loss, total_ok, total_n = 0.0, 0, 0
    for x, y in tqdm(loader, desc='train' if train else 'val', leave=False):
        x, y = x.to(device), y.to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = loss_fn(logits, y)
            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        total_loss += loss.item() * len(y)
        total_ok += (logits.argmax(1) == y).sum().item()
        total_n += len(y)
    return total_loss / total_n, total_ok / total_n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--warmup', type=int, default=2, help='Epoki trenowania samej glowy')
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--lr', type=float, default=2e-5, help='LR backbone podczas fine-tuningu')
    parser.add_argument('--head-lr', type=float, default=2e-4)
    parser.add_argument('--patience', type=int, default=7)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data-size', type=int, default=128, choices=[64, 128])
    parser.add_argument('--input-size', type=int, default=224)
    args = parser.parse_args()
    if args.warmup >= args.epochs:
        parser.error('--warmup musi byc mniejsze od --epochs')
    seed_all(args.seed)
    device = get_device()
    print(f'Device: {device} | batch={args.batch} | obraz={args.input_size}')
    print('Pierwszy trening pobierze automatycznie wagi ImageNet ConvNeXt-Tiny.')
    data = loaders(args.data_size, args.input_size, args.batch)
    model = create_model(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    for p in model.features.parameters():
        p.requires_grad = False
    optimizer = AdamW(model.classifier.parameters(), lr=args.head_lr, weight_decay=0.02)
    scheduler = None
    best_acc, best_loss, stale = -1.0, float('inf'), 0
    models_dir = ROOT / 'models'
    results_dir = ROOT / 'results' / 'convnext_tiny'
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    out = models_dir / 'best_convnext_tiny_224.pth'
    history = []
    for epoch in range(1, args.epochs + 1):
        if epoch == args.warmup + 1:
            print('Odblokowanie backbone i fine-tuning calej sieci...')
            for p in model.features.parameters():
                p.requires_grad = True
            optimizer = AdamW([
                {'params': model.features.parameters(), 'lr': args.lr},
                {'params': model.classifier.parameters(), 'lr': args.head_lr},
            ], weight_decay=0.02)
            scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - args.warmup), eta_min=1e-7)
            stale = 0
        train_loss, train_acc = run_epoch(model, data['train'], criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, data['val'], nn.CrossEntropyLoss(), device)
        if scheduler is not None:
            scheduler.step()
        row = {'epoch':epoch, 'train_loss':train_loss, 'train_acc':train_acc,
               'val_loss':val_loss, 'val_acc':val_acc}
        history.append(row)
        print(f'Epoka {epoch:02d}/{args.epochs} | train {train_acc:.2%} / {train_loss:.4f} | '
              f'val {val_acc:.2%} / {val_loss:.4f}')
        # Selekcja najwyzsze val accuracy, przy remisie nizszy val loss.
        better = val_acc > best_acc + 1e-10 or (abs(val_acc - best_acc) < 1e-10 and val_loss < best_loss)
        if better and epoch > args.warmup:
            best_acc, best_loss, stale = val_acc, val_loss, 0
            torch.save({'model_state_dict':model.state_dict(), 'epoch':epoch,
                        'val_accuracy':val_acc, 'val_loss':val_loss,
                        'input_size':args.input_size, 'data_size':args.data_size,
                        'architecture':'convnext_tiny', 'num_classes':8}, out)
            print(f'  Zapisano: {out}')
        elif epoch > args.warmup:
            stale += 1
        if epoch > args.warmup and stale >= args.patience:
            print(f'Early stopping: {args.patience} epok bez poprawy.')
            break
    with (results_dir/'history.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    print(f'Koniec. Najlepsza walidacja: {best_acc:.2%}. Model: {out}')
    print('Nie wykorzystano splitu test w treningu.')


if __name__ == '__main__':
    main()
