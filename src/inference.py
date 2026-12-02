"""Wspólna logika predykcji — bez Streamlit.

Ten moduł jest używany przez `app.py` (Streamlit) i `src/predict_cli.py` (terminal),
więc obie ścieżki liczą logity dokładnie w ten sam sposób.

Zgodność z notebookiem Kaggle (`kaggle/bloodcells_eval_calibration_kaggle.ipynb`):
* checkpoint: `torch.load(..., weights_only=True)`, wagi pod kluczem `model_state_dict`,
  `load_state_dict(strict=True)`, kontrola `class_names` i `input_size` z metadanych;
* architektura: `torchvision.models.convnext_tiny(weights=None)` z ostatnią warstwą
  `Linear(768, 8)` — tak samo dla wszystkich wariantów (częściowe zamrożenie w
  C_partial_freeze dotyczyło tylko treningu);
* preprocessing ewaluacyjny (`EVAL_TFM`): `ImageOps.exif_transpose(...).convert("RGB")`,
  `Resize((224, 224), BICUBIC)`, `ToTensor()`, `Normalize(ImageNet mean/std)`;
  bez kadrowania i bez augmentacji.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .strong_model import CLASS_NAMES as _SRC_CLASS_NAMES
from .strong_model import IMAGENET_MEAN, IMAGENET_STD

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
# Plik kalibracji szukamy najpierw obok wag, potem w katalogu wyników z Kaggle.
CALIBRATION_DIRS = (MODELS_DIR, ROOT / "outputs" / "calibration")
KAGGLE_LOGITS_DIR = ROOT / "outputs" / "logits"
KAGGLE_FINAL_COMPARISON = ROOT / "outputs" / "metrics" / "final_comparison.csv"
BLOODMNIST_NPZ = ROOT / "data" / "bloodmnist_128.npz"

# Kolejność klas = kolejność wyjść modelu. NIE ZMIENIAĆ.
CLASS_NAMES: tuple[str, ...] = tuple(_SRC_CLASS_NAMES)
# Wyłącznie do wyświetlania (polskie znaki); ta sama kolejność co CLASS_NAMES.
CLASS_LABELS_PL: tuple[str, ...] = (
    "Bazofil", "Eozynofil", "Erytroblast", "Niedojrzały granulocyt",
    "Limfocyt", "Monocyt", "Neutrofil", "Płytka krwi",
)
assert len(CLASS_NAMES) == len(CLASS_LABELS_PL) == 8

# Limity dla wgrywanych plików.
MAX_FILES = 50
MAX_FILE_MB = 10
MAX_PIXELS = 40_000_000           # ok. 40 MPix — chroni przed „bombami dekompresyjnymi”
ALLOWED_FORMATS = {"PNG", "JPEG", "MPO"}   # MPO = JPEG z iPhone'a / aparatów


class ModelUnavailable(Exception):
    """Model nie może zostać użyty (brak pliku, niezgodne wagi, brak kodu architektury)."""


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    arch: str                                   # "convnext_tiny" | "cnn_v2"
    weights: Path
    input_size: int
    interpolation: InterpolationMode
    normalize: tuple[tuple[float, ...], tuple[float, ...]] | None
    calibration_key: str | None                 # `model_key` w pliku *.calibration.json z Kaggle
    description: str = ""

    @property
    def weights_rel(self) -> str:
        return str(self.weights.relative_to(ROOT))


_CONVNEXT = dict(arch="convnext_tiny", input_size=224, interpolation=InterpolationMode.BICUBIC,
                 normalize=(IMAGENET_MEAN, IMAGENET_STD))

MODEL_SPECS: dict[str, ModelSpec] = {
    "C_partial_freeze": ModelSpec(
        key="C_partial_freeze",
        label="ConvNeXt-Tiny — C_partial_freeze",
        weights=MODELS_DIR / "convnext_ft_v2_C_partial_freeze.pth",
        calibration_key="new_C_partial_freeze",
        description="Fine-tuning z Kaggle (BloodMNIST + Raabin-WBC, częściowe zamrożenie podczas treningu).",
        **_CONVNEXT,
    ),
    "finetuned": ModelSpec(
        key="finetuned",
        label="ConvNeXt-Tiny — Fine-tuned (BloodMNIST + Raabin-WBC)",
        weights=MODELS_DIR / "best_convnext_finetuned.pth",
        calibration_key="finetuned",
        description="Wcześniejszy fine-tuning na BloodMNIST + Raabin-WBC.",
        **_CONVNEXT,
    ),
    "baseline": ModelSpec(
        key="baseline",
        label="ConvNeXt-Tiny — BloodMNIST",
        weights=MODELS_DIR / "best_convnext_tiny_224.pth",
        calibration_key="baseline",
        description="Trenowany tylko na BloodMNIST.",
        **_CONVNEXT,
    ),
    # Odziedziczone z poprzedniego app.py. Wymaga pliku src/model.py z klasą BloodCNNv2,
    # którego obecnie nie ma w projekcie — aplikacja pokaże wtedy komunikat zamiast błędu.
    # Preprocessing przepisany 1:1 z poprzedniego app.py (BILINEAR 128 px, bez normalizacji).
    "cnn_v2": ModelSpec(
        key="cnn_v2",
        label="CNN v2 — BloodMNIST",
        arch="cnn_v2",
        weights=MODELS_DIR / "best_model_v2_128.pth",
        input_size=128,
        interpolation=InterpolationMode.BILINEAR,
        normalize=None,
        calibration_key=None,
        description="Mała sieć CNN trenowana na BloodMNIST 128 px.",
    ),
}
DEFAULT_MODEL_KEY = "C_partial_freeze"


# --------------------------------------------------------------------------- urządzenie
def resolve_device(preference: str = "auto") -> torch.device:
    """`auto` → MPS (Apple Silicon) / CUDA, jeśli dostępne, w przeciwnym razie CPU."""
    if preference == "cpu":
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# --------------------------------------------------------------------------- modele
def model_status(spec: ModelSpec) -> tuple[bool, str]:
    """Szybka kontrola (bez wczytywania wag): czy plik i kod architektury są dostępne."""
    if not spec.weights.is_file():
        return False, (f"Brak pliku wag `{spec.weights_rel}`. Skopiuj plik `{spec.weights.name}` "
                       f"do katalogu `models/` w projekcie.")
    if spec.arch == "cnn_v2" and importlib.util.find_spec("src.model") is None:
        return False, ("Brak kodu architektury CNN v2 (`src/model.py` z klasą `BloodCNNv2`). "
                       "Plik wag jest, ale bez definicji sieci nie da się go bezpiecznie wczytać.")
    return True, "OK"


def _build_architecture(spec: ModelSpec) -> tuple[torch.nn.Module, torch.nn.Module]:
    """Zwraca (model, warstwa_do_Grad-CAM)."""
    if spec.arch == "convnext_tiny":
        from .strong_model import create_model
        model = create_model(pretrained=False)          # convnext_tiny(weights=None) + Linear(768, 8)
        return model, model.features[-1]
    if spec.arch == "cnn_v2":
        try:
            module = importlib.import_module("src.model")
            model = module.BloodCNNv2()
        except (ImportError, AttributeError) as exc:
            raise ModelUnavailable(model_status(spec)[1]) from exc
        return model, model.block4[0]
    raise ModelUnavailable(f"Nieznana architektura: {spec.arch}")


def read_checkpoint(path: Path) -> tuple[dict, dict]:
    """Zwraca (state_dict, metadane). Obsługuje dict z `model_state_dict` i „goły” state_dict.

    Celowo tylko `weights_only=True` — plik .pth z nieznanego źródła nie może wykonać kodu.
    """
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # uszkodzony / niekompletny plik
        raise ModelUnavailable(f"Nie można odczytać `{Path(path).name}`: {exc}") from exc
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"], {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    if isinstance(ckpt, dict) and ckpt and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        return ckpt, {}
    raise ModelUnavailable(f"Nieznany format checkpointu `{Path(path).name}` "
                           f"(oczekiwano klucza `model_state_dict` albo state_dict).")


@dataclass
class LoadedModel:
    spec: ModelSpec
    model: torch.nn.Module
    target_layer: torch.nn.Module
    device: torch.device
    input_size: int
    meta: dict = field(default_factory=dict)


def load_model(spec: ModelSpec, device: torch.device | str = "cpu") -> LoadedModel:
    ok, msg = model_status(spec)
    if not ok:
        raise ModelUnavailable(msg)
    state, meta = read_checkpoint(spec.weights)
    model, target_layer = _build_architecture(spec)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ModelUnavailable(f"Wagi `{spec.weights.name}` nie pasują do architektury "
                               f"{spec.arch} (strict=True): {str(exc)[:500]}") from exc

    names = meta.get("class_names")
    if names is not None and list(names) != list(CLASS_NAMES):
        raise ModelUnavailable(f"Kolejność klas w checkpoincie różni się od oczekiwanej: {names}")
    if int(meta.get("num_classes", len(CLASS_NAMES))) != len(CLASS_NAMES):
        raise ModelUnavailable(f"Checkpoint ma {meta.get('num_classes')} klas zamiast {len(CLASS_NAMES)}.")
    input_size = int(meta.get("input_size", spec.input_size))
    if input_size != spec.input_size:
        raise ModelUnavailable(f"Checkpoint zapisano dla wejścia {input_size} px, "
                               f"a preprocessing jest ustawiony na {spec.input_size} px.")

    device = torch.device(device)
    model = model.to(device).eval()
    return LoadedModel(spec, model, target_layer, device, input_size, meta)


# --------------------------------------------------------------------------- obrazy
def open_image(data: bytes) -> Image.Image:
    """Bajty PNG/JPEG → obraz RGB; tak jak `load_rgb` w notebooku (exif_transpose + RGB)."""
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"plik ma {len(data) / 2**20:.1f} MB (limit {MAX_FILE_MB} MB)")
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in ALLOWED_FORMATS:
                raise ValueError(f"nieobsługiwany format {im.format or 'nieznany'} (dozwolone: PNG, JPEG)")
            if im.width * im.height > MAX_PIXELS:
                raise ValueError(f"obraz {im.width}×{im.height} px jest za duży (limit {MAX_PIXELS // 10**6} MPix)")
            return ImageOps.exif_transpose(im).convert("RGB")   # convert() wymusza pełne dekodowanie
    except ValueError:
        raise
    except Exception as exc:  # UnidentifiedImageError, OSError (ucięty plik) itp.
        raise ValueError(f"nie można odczytać obrazu ({type(exc).__name__}: {exc})") from exc


def resize_for_model(spec: ModelSpec, image: Image.Image) -> Image.Image:
    """Krok 1 preprocessingu: `transforms.Resize((s, s), interpolation)` na obrazie PIL."""
    return transforms.Resize((spec.input_size, spec.input_size), interpolation=spec.interpolation)(image)


def tensor_from_resized(spec: ModelSpec, resized: Image.Image) -> torch.Tensor:
    """Krok 2 preprocessingu: `ToTensor()` (+ `Normalize`). Zwraca [3, H, W]."""
    x = transforms.functional.to_tensor(resized)
    if spec.normalize is not None:
        x = transforms.functional.normalize(x, *spec.normalize)
    return x


def eval_transform(spec: ModelSpec) -> transforms.Compose:
    """Pełny preprocessing jako jeden `Compose` — dla ConvNeXt identyczny z `EVAL_TFM` z notebooka."""
    ops = [transforms.Resize((spec.input_size, spec.input_size), interpolation=spec.interpolation),
           transforms.ToTensor()]
    if spec.normalize is not None:
        ops.append(transforms.Normalize(*spec.normalize))
    return transforms.Compose(ops)


# --------------------------------------------------------------------------- predykcja
def predict_logits(
    loaded: LoadedModel,
    resized_images: Sequence[Image.Image],
    batch_size: int = 8,
    progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Logity [n, 8] (float32) dla obrazów już przeskalowanych `resize_for_model`.

    Batche dają te same klasy co pojedyncze obrazy; logity mogą się różnić o ~1e-6
    (kolejność sumowania), co nie ma znaczenia.
    """
    out: list[torch.Tensor] = []
    total = len(resized_images)
    loaded.model.eval()
    with torch.inference_mode():
        for start in range(0, total, max(1, batch_size)):
            chunk = resized_images[start:start + batch_size]
            x = torch.stack([tensor_from_resized(loaded.spec, im) for im in chunk]).to(loaded.device)
            out.append(loaded.model(x).float().cpu())
            if progress is not None:
                progress(min(start + len(chunk), total), total)
    if not out:
        return np.zeros((0, len(CLASS_NAMES)), dtype=np.float32)
    return torch.cat(out).numpy().astype(np.float32)


def predict_files(spec_key: str, paths: Sequence[Path | str], device: str = "cpu",
                  batch_size: int = 8) -> tuple[list[str], np.ndarray, list[tuple[str, str]]]:
    """Wygodna funkcja „poza Streamlit”: ścieżki → (nazwy_ok, logity, błędy)."""
    spec = MODEL_SPECS[spec_key]
    loaded = load_model(spec, resolve_device(device))
    names, resized, errors = [], [], []
    for p in map(Path, paths):
        try:
            resized.append(resize_for_model(spec, open_image(p.read_bytes())))
            names.append(p.name)
        except (OSError, ValueError) as exc:
            errors.append((p.name, str(exc)))
    return names, predict_logits(loaded, resized, batch_size), errors


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Stabilny numerycznie softmax(logits / T) — jak `softmax_np` w notebooku."""
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def top_k(probs: np.ndarray, k: int = 3) -> list[tuple[int, float]]:
    order = np.argsort(-probs)[:k]
    return [(int(i), float(probs[i])) for i in order]


# --------------------------------------------------------------------------- kalibracja
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def find_calibration_file(spec: ModelSpec) -> Path | None:
    for directory in CALIBRATION_DIRS:
        candidate = directory / f"{spec.weights.stem}.calibration.json"
        if candidate.is_file():
            return candidate
    return None


@dataclass
class CalibrationCheck:
    path: Path | None
    config: dict | None
    ok: bool
    problems: list[str]

    @property
    def temperature(self) -> float:
        return float(self.config["temperature"]) if self.ok else 1.0

    @property
    def threshold(self) -> float | None:
        return float(self.config["threshold"]) if self.ok else None


def check_calibration(spec: ModelSpec, weights_sha256: str | None) -> CalibrationCheck:
    """Wczytuje JSON kalibracji i sprawdza, czy pasuje do TYCH wag (SHA-256), klas i rozmiaru wejścia."""
    path = find_calibration_file(spec)
    if path is None:
        return CalibrationCheck(None, None, False, ["brak pliku kalibracji"])
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return CalibrationCheck(path, None, False, [f"nie można odczytać JSON: {exc}"])

    problems = []
    if cfg.get("checkpoint") != spec.weights.name:
        problems.append(f"plik dotyczy innego checkpointu ({cfg.get('checkpoint')})")
    if weights_sha256 is None:
        problems.append("nie policzono SHA-256 wag")
    elif cfg.get("checkpoint_sha256") != weights_sha256:
        problems.append("SHA-256 wag różni się od zapisanego w JSON — wagi zostały zmienione")
    if list(cfg.get("class_names", [])) != list(CLASS_NAMES):
        problems.append("inna kolejność lub nazwy klas")
    if int(cfg.get("input_size", -1)) != spec.input_size:
        problems.append(f"inny rozmiar wejścia ({cfg.get('input_size')} zamiast {spec.input_size})")
    if spec.calibration_key and cfg.get("model_key") not in (None, spec.calibration_key):
        problems.append(f"inny model_key ({cfg.get('model_key')})")
    try:
        t = float(cfg["temperature"])
        if not (math.isfinite(t) and t > 0):
            problems.append("temperatura musi być dodatnia")
        tau = float(cfg["threshold"])
        if not 0.0 < tau < 1.0:
            problems.append("próg musi być w przedziale (0, 1)")
    except (KeyError, TypeError, ValueError):
        problems.append("brak poprawnych pól temperature/threshold")
    if cfg.get("smoke_test"):
        problems.append("plik pochodzi z przebiegu testowego (smoke_test=true)")
    return CalibrationCheck(path, cfg, not problems, problems)


def kaggle_test_risk(spec: ModelSpec) -> dict | None:
    """Pokrycie i ryzyko przy progu na zbiorach testowych z Kaggle (jeśli plik jest lokalnie)."""
    if spec.calibration_key is None or not KAGGLE_FINAL_COMPARISON.is_file():
        return None
    import csv
    with open(KAGGLE_FINAL_COMPARISON, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("model") == spec.calibration_key:
                try:
                    return {k: float(row[k]) for k in (
                        "raabin_testA_clean pokrycie@τ", "raabin_testA_clean ryzyko@τ",
                        "raabin_testB pokrycie@τ", "raabin_testB ryzyko@τ") if row.get(k)}
                except ValueError:
                    return None
    return None


# --------------------------------------------------------------------------- BloodMNIST Test
def load_bloodmnist_test(path: Path = BLOODMNIST_NPZ) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as z:
        return z["test_images"].copy(), z["test_labels"].reshape(-1).astype(np.int64).copy()


def sample_test_indices(labels: np.ndarray, classes: Sequence[int], per_class: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    picked: list[int] = []
    for c in classes:
        idx = np.flatnonzero(labels == c)
        picked += sorted(rng.choice(idx, size=min(per_class, len(idx)), replace=False).tolist())
    return picked


def array_to_png_bytes(array: np.ndarray) -> bytes:
    """Bezstratny PNG — po ponownym odczycie piksele są identyczne jak w npz."""
    buf = io.BytesIO()
    Image.fromarray(array).convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def find_kaggle_logits(spec: ModelSpec, n_test: int) -> Path | None:
    """Plik logitów z Kaggle, którego `blood_test` ma tyle wierszy, ile obrazów w lokalnym teście."""
    if spec.calibration_key is None:
        return None
    for p in sorted(KAGGLE_LOGITS_DIR.glob(f"{spec.calibration_key}_*.npz")):
        with np.load(p) as z:
            if "blood_test" in z.files and len(z["blood_test"]) == n_test:
                return p
    return None


# --------------------------------------------------------------------------- Grad-CAM
def compute_gradcam(loaded: LoadedModel, resized: Image.Image, class_id: int) -> np.ndarray:
    """Mapa Grad-CAM [H, W] w zakresie 0–1 dla jednego obrazu (przeniesione z poprzedniego app.py)."""
    tensor = tensor_from_resized(loaded.spec, resized).unsqueeze(0).to(loaded.device)
    activations, gradients = {}, {}

    def forward_hook(module, inputs, output):
        activations["value"] = output
        if output.requires_grad:
            output.register_hook(lambda grad: gradients.__setitem__("value", grad))

    handle = loaded.target_layer.register_forward_hook(forward_hook)
    try:
        loaded.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = loaded.model(tensor)
            logits[0, class_id].backward()
        if "value" not in activations or "value" not in gradients:
            raise RuntimeError("Nie zarejestrowano aktywacji lub gradientów Grad-CAM.")
        activation = activations["value"].detach()
        gradient = gradients["value"].detach()
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        heatmap = F.relu((weights * activation).sum(dim=1, keepdim=True))
        heatmap = F.interpolate(heatmap, size=tensor.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        return heatmap.cpu().numpy()
    finally:
        handle.remove()
        loaded.model.zero_grad(set_to_none=True)


def overlay_heatmap(resized: Image.Image, heatmap: np.ndarray, alpha: float = 0.40) -> Image.Image:
    import matplotlib
    rgb = np.asarray(resized, dtype=np.float32) / 255.0
    color = matplotlib.colormaps["jet"](heatmap)[..., :3]
    blended = np.clip((1 - alpha) * rgb + alpha * color, 0, 1)
    return Image.fromarray((blended * 255).astype(np.uint8))
