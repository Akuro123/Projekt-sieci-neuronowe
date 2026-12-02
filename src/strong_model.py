"""ConvNeXt Tiny, 8 klas; osobny model od CNN v2/v3."""
import torch
from torch import nn
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights

CLASS_NAMES = [
    'Bazofil', 'Eozynofil', 'Erytroblast', 'Niedojrzaly granulocyt',
    'Limfocyt', 'Monocyt', 'Neutrofil', 'Plytka krwi'
]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def create_model(pretrained=True):
    weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    model = convnext_tiny(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, len(CLASS_NAMES))
    return model


def load_checkpoint(path, device=None):
    device = device or get_device()
    try:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location='cpu')
    model = create_model(pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device).eval()
    return model, checkpoint
