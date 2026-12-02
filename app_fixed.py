"""BloodMNIST: inference and Grad-CAM for CNN v2 and ConvNeXt-Tiny."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.strong_model import (
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    create_model,
)

ROOT = Path(__file__).resolve().parent
V2_PATH = ROOT / "models" / "best_model_v2_128.pth"
CONVNEXT_PATH = ROOT / "models" / "best_convnext_tiny_224.pth"

st.set_page_config(page_title="BloodMNIST – klasyfikator", page_icon="🔬", layout="wide")
st.title("🔬 BloodMNIST – klasyfikacja komórek krwi")
st.info(
    "Demonstracja edukacyjna — nie służy do diagnostyki medycznej. "
    "Model oczekuje wykadrowanego obrazu pojedynczej komórki. "
    "Wynik Softmax nie jest miarą pewności klinicznej."
)

st.success("✅ NOWA WERSJA APP — 22.10.2026 — przesyłanie obrazu aktywne")

# Uploader zawsze widoczny PRZED wyborem modelu i wczytaniem wag.
file = st.file_uploader(
    "📤 WRZUĆ TUTAJ ZDJĘCIE KOMÓRKI (JPG/PNG)",
    type=["jpg", "jpeg", "png"],
    key="bloodmnist_upload_fixed_20261022",
)

MODELS = {
    "ConvNeXt-Tiny (nowy, 224×224)": ("convnext", CONVNEXT_PATH),
    "CNN v2 (starszy, 128×128)": ("v2", V2_PATH),
}
selected_name = st.selectbox("Wybierz model", list(MODELS))
model_type, model_path = MODELS[selected_name]

st.caption(
    "ConvNeXt-Tiny · 224×224 · transfer learning ImageNet"
    if model_type == "convnext"
    else "CNN v2 · 128×128 · trening od zera"
)
if file is None:
    st.info("Najpierw prześlij zdjęcie przez pole powyżej. Model zostanie wczytany dopiero po przesłaniu obrazu.")
    st.stop()

if not model_path.is_file():
    st.error(f"Brakuje wag: {model_path}")
    st.caption("Wypakuj best_convnext_tiny_224.pth z archiwum Kaggle do folderu models/.")
    st.stop()


@st.cache_resource(show_spinner="Wczytywanie modelu...")
def load_model(kind: str, checkpoint_path: str, modified: float):
    """Wszystko uruchamiamy na CPU dla zgodności predykcji i Grad-CAM na Macu."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if kind == "convnext":
        model = create_model(pretrained=False)  # nie pobiera ImageNet przy starcie
        state = checkpoint.get("model_state_dict", checkpoint)
        image_size = int(checkpoint.get("input_size", 224))
        target_layer = model.features[-1]
    else:
        from src.model import BloodCNNv2
        model = BloodCNNv2()
        state = checkpoint.get("model_state_dict", checkpoint)
        image_size = 128
        target_layer = model.block4[0]
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, image_size, target_layer




def prepare_image(image: Image.Image, kind: str, size: int):
    if kind == "convnext":
        tfm = transforms.Compose([
            transforms.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:
        tfm = transforms.Compose([
            transforms.Resize((size, size), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
        ])
    resized = image.resize(
        (size, size),
        Image.Resampling.BICUBIC if kind == "convnext" else Image.Resampling.BILINEAR,
    )
    return tfm(image).unsqueeze(0), resized


def gradcam_heatmap(model, layer, x, class_idx):
    """Grad-CAM dla wybranego bloku CNN / ConvNeXt, bez trwałych hooków."""
    captured = {}

    def forward_hook(module, inputs, output):
        captured["activation"] = output
        if output.requires_grad:
            output.register_hook(lambda grad: captured.__setitem__("gradient", grad))

    handle = layer.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            scores = model(x)
            scores[0, class_idx].backward()

        activation = captured["activation"].detach()
        gradient = captured["gradient"].detach()
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        heatmap = F.relu((weights * activation).sum(dim=1, keepdim=True))
        heatmap = F.interpolate(
            heatmap, size=x.shape[-2:], mode="bilinear", align_corners=False
        )[0, 0]
        lo, hi = heatmap.min(), heatmap.max()
        heatmap = (heatmap - lo) / (hi - lo + 1e-8)
        return heatmap.cpu().numpy()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


def overlay_heatmap(image, heatmap):
    import matplotlib.pyplot as plt

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    colored = plt.get_cmap("jet")(np.clip(heatmap, 0, 1))[..., :3]
    result = 0.60 * rgb + 0.40 * colored
    return Image.fromarray(np.uint8(np.clip(result, 0, 1) * 255))


try:
    original = Image.open(file).convert("RGB")
    # Rozmiar jest znany przed wczytaniem modelu.
    image_size = 224 if model_type == "convnext" else 128
    tensor, resized = prepare_image(original, model_type, image_size)
except Exception as error:
    st.error(f"Nie można odczytać obrazu: {error}")
    st.stop()

with st.spinner("Ładowanie modelu i przygotowanie analizy..."):
    try:
        model, image_size, target_layer = load_model(
            model_type, str(model_path), model_path.stat().st_mtime
        )
    except Exception as error:
        st.error(f"Nie udało się wczytać modelu: {error}")
        st.stop()

with torch.inference_mode():
    logits = model(tensor)
    probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
    predicted = int(np.argmax(probabilities))

left, right = st.columns(2)
with left:
    st.image(original, caption="Przesłany obraz", use_container_width=True)
with right:
    st.subheader(f"Wynik: {CLASS_NAMES[predicted]}")
    st.metric("Softmax dla przewidzianej klasy", f"{probabilities[predicted] * 100:.2f}%")
    st.caption("Wysoki wynik Softmax nie gwarantuje poprawnej klasyfikacji.")
    chart = pd.DataFrame({
        "Klasa": CLASS_NAMES,
        "Softmax (%)": probabilities * 100,
    }).set_index("Klasa")
    st.bar_chart(chart, horizontal=True)

st.divider()
if st.button("🔍 Pokaż Grad-CAM"):
    try:
        with st.spinner("Generowanie mapy Grad-CAM..."):
            heatmap = gradcam_heatmap(model, target_layer, tensor, predicted)
            overlay = overlay_heatmap(resized, heatmap)
        a, b = st.columns(2)
        a.image(resized, caption=f"Obraz {image_size}×{image_size}", use_container_width=True)
        b.image(overlay, caption=f"Grad-CAM: {CLASS_NAMES[predicted]}", use_container_width=True)
        st.caption(
            "Grad-CAM to przybliżona wizualizacja obszarów wpływających na wynik, "
            "nie dowód poprawności rozpoznania."
        )
    except Exception as error:
        st.error(f"Nie udało się obliczyć Grad-CAM: {error}")
