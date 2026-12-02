"""BloodMNIST — Streamlit: CNN v2 / ConvNeXt-Tiny, klasyfikacja i Grad-CAM."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode

ROOT = Path(__file__).resolve().parent

MODELS = {
    "ConvNeXt-Tiny — Fine-tuned (BloodMNIST + Raabin-WBC)": (
        "convnext",
        ROOT / "models" / "best_convnext_finetuned.pth",
    ),
    "ConvNeXt-Tiny — BloodMNIST": (
        "convnext",
        ROOT / "models" / "best_convnext_tiny_224.pth",
    ),
    "CNN v2 — BloodMNIST": (
        "cnn_v2",
        ROOT / "models" / "best_model_v2_128.pth",
    ),
}

st.set_page_config(page_title="BloodMNIST — klasyfikator", page_icon="🔬", layout="wide")
st.title("🔬 BloodMNIST — klasyfikacja komórek krwi")
st.caption("WERSJA 3 — pole dodawania obrazu widoczne przed ładowaniem modelu")
st.warning(
    "Aplikacja edukacyjna, nie do diagnostyki medycznej. "
    "Wynik Softmax nie jest skalibrowanym prawdopodobieństwem diagnozy."
)

# UI jest renderowane ZANIM zaczniemy ładować ciężki model.
uploaded = st.file_uploader(
    "📤 Wybierz zdjęcie komórki (JPG, JPEG lub PNG)",
    type=["jpg", "jpeg", "png"],
    key="bloodmnist_image_v3",
)
selected = st.selectbox("Wybierz model", list(MODELS.keys()), index=0)
kind, weights_file = MODELS[selected]

if uploaded is None:
    st.info("Dodaj zdjęcie w polu powyżej, aby uruchomić klasyfikację.")
    st.stop()

if not weights_file.is_file():
    st.error(f"Nie znaleziono wag modelu: {weights_file}")
    st.stop()

try:
    original = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
except Exception as exc:
    st.error(f"Nie mogę odczytać obrazu: {exc}")
    st.stop()


@st.cache_resource(show_spinner="Wczytywanie wag modelu...")
def load_model(model_kind: str, weight_path: str, modification_time: int):
    # modification_time służy do odświeżenia cache po podmianie pliku wag.
    del modification_time
    if model_kind == "convnext":
        from src.strong_model import create_model, CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD
        model = create_model(pretrained=False)
        fallback_size = 224
        target_layer = model.features[-1]
        normalization = (IMAGENET_MEAN, IMAGENET_STD)
    else:
        from src.model import BloodCNNv2
        from src.dataset import CLASS_NAMES
        model = BloodCNNv2()
        fallback_size = 128
        target_layer = model.block4[0]
        normalization = None

    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        size = int(checkpoint.get("input_size", fallback_size))
    else:
        state_dict = checkpoint
        size = fallback_size

    model.load_state_dict(state_dict, strict=True)
    model.cpu().eval()
    return model, list(CLASS_NAMES), size, target_layer, normalization


UNCERTAIN_MESSAGE = "Nie jestem pewien — zdjęcie może nie pasować do klas lub danych treningowych"


def load_calibration(weight_path):
    """Wczytuje <wagi>.calibration.json (temperatura + próg) z notebooka; brak pliku -> None."""
    path = Path(weight_path).with_suffix(".calibration.json")
    if not path.is_file():
        return None
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("checkpoint") != Path(weight_path).name:
        raise ValueError(f"{path.name} dotyczy innego checkpointu: {config.get('checkpoint')}")
    if float(config["temperature"]) <= 0:
        raise ValueError("Temperatura musi być dodatnia.")
    return config


def calibrated_probabilities(logits, temperature=1.0):
    # Temperatura nie zmienia klasy z największym logitem, zmienia tylko wartości Softmax.
    return torch.softmax(logits / float(temperature), dim=1)


def get_input(image, size, normalization):
    method = InterpolationMode.BICUBIC if normalization else InterpolationMode.BILINEAR
    operations = [transforms.Resize((size, size), interpolation=method), transforms.ToTensor()]
    if normalization:
        operations.append(transforms.Normalize(*normalization))
    tensor = transforms.Compose(operations)(image).unsqueeze(0)
    resized = image.resize(
        (size, size),
        Image.Resampling.BICUBIC if normalization else Image.Resampling.BILINEAR,
    )
    return tensor, resized


def compute_gradcam(model, layer, tensor, class_id):
    activations = {}
    gradients = {}

    def forward_hook(module, inputs, output):
        activations["value"] = output
        if output.requires_grad:
            output.register_hook(lambda grad: gradients.__setitem__("value", grad))

    handle = layer.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(tensor)
            logits[0, class_id].backward()
        if "value" not in activations or "value" not in gradients:
            raise RuntimeError("Nie zarejestrowano aktywacji lub gradientów Grad-CAM.")
        activation = activations["value"].detach()
        gradient = gradients["value"].detach()
        if activation.ndim != 4 or gradient.ndim != 4:
            raise RuntimeError(f"Niewłaściwy kształt aktywacji: {tuple(activation.shape)}")
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        heatmap = F.relu((weights * activation).sum(dim=1, keepdim=True))
        heatmap = F.interpolate(
            heatmap, size=tensor.shape[-2:], mode="bilinear", align_corners=False
        )[0, 0]
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        return heatmap.cpu().numpy()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


def overlay_heatmap(resized_image, heatmap):
    import matplotlib.pyplot as plt
    rgb = np.asarray(resized_image, dtype=np.float32) / 255.0
    color = plt.get_cmap("jet")(heatmap)[..., :3]
    blended = np.clip(0.60 * rgb + 0.40 * color, 0, 1)
    return Image.fromarray((blended * 255).astype(np.uint8))


with st.spinner("Przygotowywanie modelu i obrazu..."):
    try:
        model, names, size, layer, normalization = load_model(
            kind, str(weights_file), weights_file.stat().st_mtime_ns
        )
        calibration = load_calibration(weights_file) if kind == "convnext" else None
        temperature = float(calibration["temperature"]) if calibration else 1.0
        tensor, resized = get_input(original, size, normalization)
        with torch.inference_mode():
            logits = model(tensor)
            probabilities = calibrated_probabilities(logits, temperature)[0].cpu().numpy()
        predicted = int(np.argmax(probabilities))
    except Exception as exc:
        st.error(f"Błąd podczas ładowania lub klasyfikacji: {exc}")
        st.exception(exc)
        st.stop()

left, right = st.columns(2)
with left:
    st.image(original, caption="Przesłane zdjęcie", use_container_width=True)
with right:
    st.subheader(f"Rozpoznana klasa: {names[predicted]}")
    if calibration is None:
        st.metric("Wynik Softmax (bez kalibracji)", f"{probabilities[predicted] * 100:.2f}%")
        st.caption("Brak pliku kalibracji dla tego modelu — odmowa odpowiedzi jest wyłączona.")
    else:
        st.metric(f"Wynik Softmax (skalibrowany, T={temperature:.2f})", f"{probabilities[predicted] * 100:.2f}%")
        if probabilities[predicted] < float(calibration["threshold"]):
            st.warning(f"{UNCERTAIN_MESSAGE} (wynik poniżej progu {float(calibration['threshold']):.2f}).")
        st.caption("Próg nie wykrywa niezawodnie obrazów spoza domeny; wysoki wynik nie gwarantuje poprawnej klasy.")
    frame = pd.DataFrame({"Klasa": names, "Wynik (%)": probabilities * 100})
    st.bar_chart(frame.set_index("Klasa"))

st.divider()
if st.button("🔍 Pokaż Grad-CAM"):
    with st.spinner("Generowanie mapy Grad-CAM..."):
        try:
            heatmap = compute_gradcam(model, layer, tensor, predicted)
            overlay = overlay_heatmap(resized, heatmap)
            a, b = st.columns(2)
            a.image(resized, caption=f"Obraz {size} × {size}", use_container_width=True)
            b.image(overlay, caption=f"Grad-CAM — {names[predicted]}", use_container_width=True)
            st.caption("Grad-CAM wskazuje regiony wpływające na wynik, nie dowodzi jego poprawności.")
        except Exception as exc:
            st.error(f"Błąd Grad-CAM: {exc}")
            st.exception(exc)
