"""BloodMNIST 128px -> 224px. Split test nigdy nie sluzy do doboru hiperparametrow."""
from pathlib import Path
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from .strong_model import IMAGENET_MEAN, IMAGENET_STD

ROOT = Path(__file__).resolve().parent.parent


def transform(train=False, size=224):
    ops = [transforms.Resize((size, size), interpolation=InterpolationMode.BICUBIC)]
    if train:
        ops += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(180, interpolation=InterpolationMode.BILINEAR),
            transforms.ColorJitter(brightness=.15, contrast=.15, saturation=.10, hue=.015),
            transforms.RandomApply([transforms.GaussianBlur(3, sigma=(.1, 1.0))], p=.10),
        ]
    ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(ops)


class BloodDataset(Dataset):
    def __init__(self, images, labels, tfm):
        self.images = images
        self.labels = labels.reshape(-1).astype(np.int64)
        self.tfm = tfm

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = Image.fromarray(self.images[idx]).convert('RGB')
        return self.tfm(image), int(self.labels[idx])


def loaders(data_size=128, input_size=224, batch_size=8):
    path = ROOT / 'data' / f'bloodmnist_{data_size}.npz'
    if not path.exists():
        raise FileNotFoundError(f'Nie ma pliku {path}')
    with np.load(path) as npz:
        splits = {
            name: (npz[f'{name}_images'].copy(), npz[f'{name}_labels'].copy())
            for name in ('train', 'val', 'test')
        }
    return {
        name: DataLoader(
            BloodDataset(*splits[name], transform(name == 'train', input_size)),
            batch_size=batch_size, shuffle=(name == 'train'),
            num_workers=0, pin_memory=False,
        )
        for name in ('train', 'val', 'test')
    }
