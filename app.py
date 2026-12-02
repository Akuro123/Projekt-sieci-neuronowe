"""Klasyfikator komórek krwi — aplikacja edukacyjna (Streamlit).

Przebieg: wybierz model → dodaj zdjęcia → „Analizuj” → wyniki.
Cała logika modelu jest w `src/inference.py` (wspólna z `src/predict_cli.py`).

Uruchomienie z katalogu projektu:  streamlit run app.py
"""
from __future__ import annotations

import base64
import hashlib
import io
import time

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.inference import (
    BLOODMNIST_NPZ, CLASS_LABELS_PL, DEFAULT_MODEL_KEY, MAX_FILE_MB, MAX_FILES, MODEL_SPECS,
    ModelUnavailable, array_to_png_bytes, check_calibration, compute_gradcam, kaggle_test_risk,
    load_bloodmnist_test, load_model, model_status, open_image, overlay_heatmap, predict_logits,
    resize_for_model, resolve_device, sample_test_indices, sha256_file, softmax, top_k,
)

THUMB_PX = 256
SCORE_LABEL = "Punktacja modelu"
SCORE_HELP = ("Wynik Softmax dla przewidzianej klasy. To NIE jest dokładność ani pewność diagnozy — "
              "model może się mylić także przy bardzo wysokiej punktacji, zwłaszcza na zdjęciach "
              "z innego mikroskopu, innego barwienia lub innego kadru niż w danych treningowych.")

st.set_page_config(page_title="Klasyfikator komórek krwi", page_icon="🔬", layout="wide")


# ============================================================================ cache
@st.cache_resource(show_spinner=False, max_entries=6)
def get_model(key: str, device: str, mtime_ns: int):
    """Wczytany model (cache per plik wag + urządzenie). mtime odświeża cache po podmianie pliku."""
    del mtime_ns
    return load_model(MODEL_SPECS[key], device)


@st.cache_data(show_spinner=False, max_entries=16)
def weights_sha256(path: str, mtime_ns: int, size: int) -> str:
    del mtime_ns, size
    return sha256_file(path)


@st.cache_resource(show_spinner="Wczytywanie BloodMNIST Test…")
def bloodmnist_test(mtime_ns: int):
    del mtime_ns
    return load_bloodmnist_test()


def cached_model(key: str, device: str):
    w = MODEL_SPECS[key].weights
    return get_model(key, device, w.stat().st_mtime_ns)


def calibration_for(key: str):
    spec = MODEL_SPECS[key]
    if spec.calibration_key is None:
        return None
    sha = None
    if spec.weights.is_file():
        stat = spec.weights.stat()
        sha = weights_sha256(str(spec.weights), stat.st_mtime_ns, stat.st_size)
    return check_calibration(spec, sha)


# ============================================================================ pomocnicze
def thumbnail(image: Image.Image, px: int = THUMB_PX) -> Image.Image:
    thumb = image.copy()
    thumb.thumbnail((px, px), Image.Resampling.LANCZOS)
    return thumb


def data_uri(image: Image.Image, px: int = 72) -> str:
    small = thumbnail(image, px)
    buf = io.BytesIO()
    small.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def model_label(key: str) -> str:
    ok, _ = model_status(MODEL_SPECS[key])
    return MODEL_SPECS[key].label + ("" if ok else "  ⚠️ niedostępny")


def unique_names(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n} ({seen[n]})")
    return out


# ============================================================================ nagłówek
st.title("🔬 Klasyfikator komórek krwi")
st.info(
    "**Aplikacja edukacyjna, nie narzędzie diagnostyczne.** Model rozpoznaje tylko **8 klas** "
    "(bazofil, eozynofil, erytroblast, niedojrzały granulocyt, limfocyt, monocyt, neutrofil, płytka krwi) "
    "i oczekuje kadru z **pojedynczą komórką** w stylu BloodMNIST. Nie wykrywa komórek na zdjęciu całego "
    "rozmazu — każde zdjęcie dostaje dokładnie jedną z 8 klas, nawet jeśli nie przedstawia żadnej z nich.",
    icon="ℹ️",
)

# ============================================================================ pasek boczny
with st.sidebar:
    st.header("1. Model")
    model_keys = list(MODEL_SPECS)
    key_a = st.selectbox("Model", model_keys, index=model_keys.index(DEFAULT_MODEL_KEY),
                         format_func=model_label, key="model_a")
    st.caption(MODEL_SPECS[key_a].description)
    ok_a, msg_a = model_status(MODEL_SPECS[key_a])
    if not ok_a:
        st.error(msg_a)

    compare = st.toggle("Porównaj z drugim modelem", key="compare",
                        help="Te same zdjęcia zostaną ocenione przez dwa modele; rozbieżności zostaną zaznaczone.")
    key_b = None
    if compare:
        others = [k for k in model_keys if k != key_a]
        default_b = "finetuned" if "finetuned" in others else others[0]
        key_b = st.selectbox("Drugi model", others, index=others.index(default_b),
                             format_func=model_label, key="model_b")
        ok_b, msg_b = model_status(MODEL_SPECS[key_b])
        if not ok_b:
            st.error(msg_b)

    with st.expander("Ustawienia obliczeń"):
        device_pref = st.radio(
            "Urządzenie", ["auto", "cpu"], horizontal=True, key="device",
            format_func=lambda d: "Automatycznie (MPS → CPU)" if d == "auto" else "Tylko CPU",
            help="Na Macu z Apple Silicon „Automatycznie” używa GPU (MPS). Jeśli MPS zawiedzie, "
                 "aplikacja sama przełączy się na CPU. CPU daje wyniki najbliższe notebookowi.")
        batch_size = st.slider("Rozmiar batcha", 1, 32, 8, key="batch")

    st.header("Kalibracja i niepewność")
    st.caption("Opcje poniżej zmieniają tylko sposób wyświetlania — nie wymagają ponownej analizy.")
    use_temperature = st.toggle("Pokaż punktację po kalibracji temperaturą", key="use_temperature",
                                help="softmax(logity / T). Temperatura nie zmienia przewidzianej klasy.")
    use_threshold = st.toggle("🧪 Eksperymentalny próg odmowy", key="use_threshold",
                              help="Oznacza zdjęcia, dla których skalibrowana punktacja jest poniżej progu τ.")
    for k in [key_a] + ([key_b] if key_b else []):
        cal = calibration_for(k)
        with st.expander(f"Kalibracja: {MODEL_SPECS[k].label}"):
            if cal is None:
                st.write("Ten model nie ma pliku kalibracji — punktacja zawsze bez temperatury, bez progu.")
                continue
            if not cal.ok:
                st.warning("Kalibracja **nieużywana**: " + "; ".join(cal.problems))
                if cal.path:
                    st.caption(f"Plik: `{cal.path.name}`")
                continue
            c = cal.config
            st.success("Plik pasuje do wag (SHA-256), kolejności klas i rozmiaru wejścia.")
            st.markdown(
                f"- **T = {cal.temperature:.3f}** — dopasowana na: {', '.join(c.get('fit_sets', []))}\n"
                f"- **τ = {cal.threshold:.2f}** — dobrany na: {', '.join(c.get('threshold_sets', []))}\n"
                f"- reguła: {c.get('threshold_rule', '—')}\n"
                f"- plik: `{cal.path.parent.name}/{cal.path.name}`"
            )
            risk = kaggle_test_risk(MODEL_SPECS[k])
            if risk and "raabin_testB ryzyko@τ" in risk:
                st.caption(
                    f"Na zbiorze z innego źródła (Raabin TestB) przy tym progu model odpowiadał na "
                    f"{pct(risk.get('raabin_testB pokrycie@τ', float('nan')))} zdjęć, a błędnych było "
                    f"{pct(risk['raabin_testB ryzyko@τ'])} z przyjętych — próg nie chroni przed zmianą domeny.")
    if use_threshold:
        st.warning(
            "Próg został dobrany na walidacji BloodMNIST i Raabin-WBC (zdjęcia pojedynczych komórek) tak, "
            "aby ograniczyć błędy na **tych** danych. Nie jest detektorem zdjęć „z internetu” ani spoza 8 klas: "
            "obraz zupełnie innego typu może dostać punktację wyższą niż τ. Sam wysoki Softmax nie oznacza "
            "poprawności.", icon="🧪")

# ============================================================================ 2. zdjęcia
st.header("2. Dodaj zdjęcia")
has_npz = BLOODMNIST_NPZ.is_file()
sources = ["upload"] + (["bloodmnist"] if has_npz else [])
source = st.radio(
    "Źródło", sources, horizontal=True, key="source", label_visibility="collapsed",
    format_func=lambda s: "📤 Moje zdjęcia" if s == "upload" else "🧪 Przykłady z BloodMNIST Test",
)

items: list[dict] = []          # {"name", "data": bytes, "true": int|None, "id": str}
if source == "upload":
    uploaded = st.file_uploader(
        f"Przeciągnij jedno lub kilka zdjęć PNG/JPEG (maks. {MAX_FILES} plików, {MAX_FILE_MB} MB każdy)",
        type=["png", "jpg", "jpeg"], accept_multiple_files=True, key="uploader",
        help="Najlepiej zdjęcia z pojedynczą, wyśrodkowaną komórką — podobne do BloodMNIST.",
    )
    uploaded = uploaded or []
    if len(uploaded) > MAX_FILES:
        st.warning(f"Wybrano {len(uploaded)} plików — przeanalizuję tylko pierwsze {MAX_FILES}.")
        uploaded = uploaded[:MAX_FILES]
    names = unique_names([f.name for f in uploaded])
    for f, name in zip(uploaded, names):
        items.append({"name": name, "data": f.getvalue(), "true": None, "id": f.file_id})
else:
    st.caption("Losowe obrazy ze zbioru testowego BloodMNIST (128 px) z prawdziwą etykietą — "
               "pozwalają sprawdzić model na danych z tej samej domeny co trening.")
    c1, c2, c3 = st.columns([3, 1, 1])
    chosen = c1.multiselect("Klasy", list(range(8)), default=[7, 4], format_func=lambda i: CLASS_LABELS_PL[i],
                            key="ex_classes")
    per_class = c2.number_input("Ile z każdej klasy", 1, 10, 4, key="ex_per_class")
    seed = c3.number_input("Ziarno losowania", 0, 10_000, 0, key="ex_seed")
    if chosen:
        images_np, labels_np = bloodmnist_test(BLOODMNIST_NPZ.stat().st_mtime_ns)
        for i in sample_test_indices(labels_np, chosen, int(per_class), int(seed)):
            items.append({"name": f"bloodmnist_test_{i}.png", "data": array_to_png_bytes(images_np[i]),
                          "true": int(labels_np[i]), "id": f"npz:{i}"})

if items:
    with st.expander(f"Podgląd ({len(items)})", expanded=len(items) <= 8):
        cols = st.columns(8)
        for n, it in enumerate(items):
            with cols[n % 8]:
                try:
                    with Image.open(io.BytesIO(it["data"])) as im:
                        im.draft("RGB", (THUMB_PX, THUMB_PX))   # szybki podgląd dużych JPEG
                        st.image(thumbnail(im.convert("RGB"), 160), caption=it["name"], width="stretch")
                except Exception:
                    st.markdown(f"⚠️ `{it['name']}`  \nnie da się wyświetlić")
else:
    st.caption("Nie dodano jeszcze zdjęć.")

# ============================================================================ 3. analiza
st.header("3. Analizuj")
models_run = [key_a] + ([key_b] if key_b else [])
models_ok = all(model_status(MODEL_SPECS[k])[0] for k in models_run)
signature = hashlib.sha1(repr(([it["id"] for it in items], models_run, source)).encode()).hexdigest()

run = st.button("🔍 Analizuj", type="primary", disabled=not items or not models_ok)
if not models_ok:
    st.caption("Wybrany model jest niedostępny — zmień model w panelu po lewej.")


def run_analysis() -> dict:
    progress = st.progress(0.0, text="Przygotowanie zdjęć…")
    ok_items, errors = [], []
    for n, it in enumerate(items):
        try:
            image = open_image(it["data"])
            ok_items.append({"name": it["name"], "true": it["true"], "thumb": thumbnail(image), "image": image})
        except ValueError as exc:
            errors.append({"Plik": it["name"], "Błąd": str(exc)})
        progress.progress((n + 1) / len(items) / 3, text=f"Wczytywanie zdjęć {n + 1}/{len(items)}")

    result = {"signature": signature, "source": source, "models": models_run, "items": ok_items,
              "errors": errors, "logits": {}, "resized": {}, "device": {}, "notes": []}
    for m, key in enumerate(models_run):
        spec = MODEL_SPECS[key]
        resized = [resize_for_model(spec, it["image"]) for it in ok_items]
        result["resized"][key] = resized
        base, span = (1 + m * 2 / len(models_run)) / 3, 2 / len(models_run) / 3

        def report(done, total, _base=base, _span=span, _label=spec.label):
            progress.progress(min(1.0, _base + _span * done / max(total, 1)),
                              text=f"{_label}: {done}/{total} zdjęć")

        device = str(resolve_device(device_pref))
        try:
            loaded = cached_model(key, device)
            result["logits"][key] = predict_logits(loaded, resized, batch_size, report)
        except RuntimeError as exc:
            if device == "cpu":
                raise
            result["notes"].append(f"{spec.label}: {device.upper()} zgłosiło błąd ({str(exc)[:120]}…) — "
                                   f"obliczenia wykonano na CPU.")
            device = "cpu"
            loaded = cached_model(key, device)
            result["logits"][key] = predict_logits(loaded, resized, batch_size, report)
        result["device"][key] = device
    for it in ok_items:
        del it["image"]          # pełne obrazy nie są potrzebne po analizie (oszczędność pamięci)
    progress.empty()
    return result


if run:
    started = time.perf_counter()
    try:
        with st.spinner("Analiza…"):
            st.session_state["analysis"] = run_analysis()
        st.session_state["analysis"]["seconds"] = time.perf_counter() - started
        st.session_state.pop("gradcam", None)
    except ModelUnavailable as exc:
        st.error(f"Nie można użyć modelu: {exc}")
    except Exception as exc:
        st.error(f"Nieoczekiwany błąd analizy: {exc}")
        st.exception(exc)

# ============================================================================ 4. wyniki
analysis = st.session_state.get("analysis")
if analysis is None:
    st.stop()
if analysis["signature"] != signature:
    st.info("Zdjęcia, źródło lub model zmieniły się od ostatniej analizy — kliknij **Analizuj**, "
            "aby zobaczyć aktualne wyniki.")
    st.stop()

st.header("4. Wyniki")
res_items, res_models = analysis["items"], analysis["models"]
is_examples = analysis["source"] == "bloodmnist"
cal = {k: calibration_for(k) for k in res_models}
cal_ok = {k: (cal[k] is not None and cal[k].ok) for k in res_models}


def scores_for(key: str) -> tuple[np.ndarray, np.ndarray | None, float]:
    """(wyświetlana punktacja, skalibrowana punktacja do progu lub None, użyte T)."""
    logits = analysis["logits"][key]
    t_cal = cal[key].temperature if cal_ok[key] else 1.0
    calibrated = softmax(logits, t_cal) if cal_ok[key] else None
    if use_temperature and cal_ok[key]:
        return calibrated, calibrated, t_cal
    return softmax(logits), calibrated, 1.0


S = {k: scores_for(k) for k in res_models}
for k in res_models:
    if (use_temperature or use_threshold) and not cal_ok[k]:
        st.caption(f"⚠️ {MODEL_SPECS[k].label}: brak poprawnej kalibracji — punktacja bez temperatury, próg wyłączony.")
for note in analysis["notes"]:
    st.warning(note)
if analysis["errors"]:
    st.error(f"Nie udało się odczytać {len(analysis['errors'])} plików — pozostałe przeanalizowano normalnie.")
    st.dataframe(pd.DataFrame(analysis["errors"]), hide_index=True, width="stretch")
if not res_items:
    st.stop()


def pred_of(key: str, i: int) -> tuple[int, float, bool | None]:
    probs, calibrated, _ = S[key]
    cls = int(probs[i].argmax())
    below = None
    if use_threshold and calibrated is not None:
        below = bool(calibrated[i].max() < cal[key].threshold)
    return cls, float(probs[i][cls]), below


ka = res_models[0]
kb = res_models[1] if len(res_models) > 1 else None
disagree = [kb is not None and pred_of(ka, i)[0] != pred_of(kb, i)[0] for i in range(len(res_items))]

# ---------------------------------------------------------------- podsumowanie
m = st.columns(4)
m[0].metric("Przeanalizowane zdjęcia", len(res_items))
m[1].metric("Pliki z błędem", len(analysis["errors"]))
if kb:
    m[2].metric("Rozbieżności modeli", sum(disagree))
if is_examples:
    hits = sum(pred_of(ka, i)[0] == it["true"] for i, it in enumerate(res_items))
    m[3].metric("Zgodne z etykietą (model 1)", f"{hits}/{len(res_items)}",
                help="Tylko dla wylosowanych przykładów — to nie jest ogólna dokładność modelu.")
devices = ", ".join(f"{MODEL_SPECS[k].label.split('—')[-1].strip()}: {analysis['device'][k].upper()}" for k in res_models)
st.caption(f"Czas analizy: {analysis.get('seconds', 0):.1f} s · urządzenie: {devices} · "
           f"punktacja {'po kalibracji temperaturą' if use_temperature else 'Softmax bez kalibracji'}")
if kb and any(disagree):
    st.caption("Rozbieżność oznacza tylko, że modele wskazały różne klasy — **nie** wiadomo z niej, "
               "który ma rację (może się też mylić każdy z nich).")

only_disagree = st.toggle("Pokaż tylko rozbieżności", key="only_disagree") if kb and any(disagree) else False

# ---------------------------------------------------------------- karty
tab_cards, tab_table = st.tabs(["🗂️ Karty", "📋 Tabela zbiorcza"])
with tab_cards:
    visible = [i for i in range(len(res_items)) if not only_disagree or disagree[i]]
    n_cols = 4 if len(visible) > 1 else 2
    cols = st.columns(n_cols)
    for pos, i in enumerate(visible):
        it = res_items[i]
        with cols[pos % n_cols].container(border=True):
            st.image(it["thumb"], width="stretch")
            st.markdown(f"`{it['name']}`")
            for key in res_models:
                cls, score, below = pred_of(key, i)
                prefix = f"*{MODEL_SPECS[key].label.split('—')[-1].strip()}:* " if kb else ""
                st.markdown(f"{prefix}**{CLASS_LABELS_PL[cls]}**")
                st.caption(f"{SCORE_LABEL}: **{pct(score)}**", help=SCORE_HELP)
                if below:
                    st.markdown(f"❔ :orange[Poniżej progu τ={cal[key].threshold:.2f} — "
                                f"„{cal[key].config.get('uncertain_message', 'Nie jestem pewien')}”]")
            if disagree[i]:
                st.markdown("⚠️ :orange[**Rozbieżność modeli**]")
            if it["true"] is not None:
                ok = pred_of(ka, i)[0] == it["true"]
                st.markdown(f"Etykieta: **{CLASS_LABELS_PL[it['true']]}** — "
                            + (":green[✅ zgodne]" if ok else ":red[❌ niezgodne]")
                            + (" (model 1)" if kb else ""))
            with st.expander("Szczegóły"):
                for key in res_models:
                    probs, _, t_used = S[key]
                    if kb:
                        st.markdown(f"**{MODEL_SPECS[key].label}**")
                    st.dataframe(
                        pd.DataFrame([{"Klasa": CLASS_LABELS_PL[c], SCORE_LABEL: p}
                                      for c, p in top_k(probs[i], 3)]),
                        hide_index=True, width="stretch",
                        column_config={SCORE_LABEL: st.column_config.ProgressColumn(
                            SCORE_LABEL, format="percent", min_value=0.0, max_value=1.0)})
                    logits = analysis["logits"][key][i]
                    st.caption(f"T = {t_used:.3f} · logity: " + ", ".join(f"{v:+.2f}" for v in logits))

# ---------------------------------------------------------------- tabela + CSV
rows, rows_csv = [], []
for i, it in enumerate(res_items):
    row = {"Miniatura": data_uri(it["thumb"]), "Plik": it["name"]}
    csv_row = {"plik": it["name"]}
    if it["true"] is not None:
        row["Etykieta"] = csv_row["etykieta"] = CLASS_LABELS_PL[it["true"]]
    for n, key in enumerate(res_models, start=1):
        cls, score, below = pred_of(key, i)
        probs = S[key][0][i]
        sfx = f" (model {n})" if kb else ""
        row[f"Klasa{sfx}"] = CLASS_LABELS_PL[cls]
        row[f"{SCORE_LABEL}{sfx}"] = score
        csv_row.update({f"model_{n}": MODEL_SPECS[key].label, f"klasa_{n}": CLASS_LABELS_PL[cls],
                        f"punktacja_modelu_{n}": round(score, 6), f"temperatura_{n}": S[key][2]})
        for r, (c, p) in enumerate(top_k(probs, 3)[1:], start=2):
            csv_row[f"top{r}_klasa_{n}"] = CLASS_LABELS_PL[c]
            csv_row[f"top{r}_punktacja_{n}"] = round(p, 6)
        if below is not None:
            row[f"Poniżej progu{sfx}"] = below
            csv_row[f"ponizej_progu_{n}"] = below
        for c, v in enumerate(analysis["logits"][key][i]):
            csv_row[f"logit_{n}_{CLASS_LABELS_PL[c]}"] = round(float(v), 6)
    if it["true"] is not None:
        row["Zgodne z etykietą"] = csv_row["zgodne_z_etykieta_model_1"] = pred_of(ka, i)[0] == it["true"]
    if kb:
        row["Rozbieżność"] = csv_row["rozbieznosc"] = disagree[i]
    rows.append(row)
    rows_csv.append(csv_row)

with tab_table:
    table = pd.DataFrame(rows)
    if only_disagree:
        table = table[table["Rozbieżność"]]
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "Miniatura": st.column_config.ImageColumn("Miniatura", width="small"),
            **{c: st.column_config.NumberColumn(c, format="percent", help=SCORE_HELP)
               for c in table.columns if c.startswith(SCORE_LABEL)},
        })
    st.download_button(
        "⬇️ Pobierz CSV", pd.DataFrame(rows_csv).to_csv(index=False).encode("utf-8-sig"),
        file_name="wyniki_klasyfikacji.csv", mime="text/csv", on_click="ignore")


# ---------------------------------------------------------------- Grad-CAM (jedno zdjęcie)
@st.fragment
def gradcam_panel():
    st.subheader("Grad-CAM dla wybranego zdjęcia (opcjonalnie)")
    st.caption("Mapa liczona tylko dla jednego zdjęcia, na CPU. Pokazuje regiony, które wpłynęły na wynik — "
               "nie dowodzi, że wynik jest poprawny.")
    c1, c2, c3 = st.columns([3, 2, 1], vertical_alignment="bottom")
    idx = c1.selectbox("Zdjęcie", range(len(res_items)), format_func=lambda i: res_items[i]["name"], key="gc_img")
    key = c2.selectbox("Model", res_models, format_func=lambda k: MODEL_SPECS[k].label, key="gc_model") \
        if kb else ka
    go = c3.button("Pokaż Grad-CAM", key="gc_go")
    cache = st.session_state.setdefault("gradcam", {})
    ck = (analysis["signature"], key, idx)
    if go and ck not in cache:
        with st.spinner("Liczenie Grad-CAM…"):
            try:
                loaded = cached_model(key, "cpu")
                resized = analysis["resized"][key][idx]
                cls = int(analysis["logits"][key][idx].argmax())
                cache[ck] = (resized, overlay_heatmap(resized, compute_gradcam(loaded, resized, cls)), cls)
            except Exception as exc:
                st.error(f"Błąd Grad-CAM: {exc}")
                return
    if ck in cache:
        resized, overlay, cls = cache[ck]
        a, b, _ = st.columns([1, 1, 2])
        a.image(resized, caption=f"Wejście modelu {resized.width}×{resized.height}", width="stretch")
        b.image(overlay, caption=f"Grad-CAM — {CLASS_LABELS_PL[cls]}", width="stretch")


st.divider()
gradcam_panel()
