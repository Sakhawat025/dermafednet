"""DermaFedNet - Privacy-Preserving Skin Lesion Diagnosis & Grad-CAM XAI (Streamlit).

Run:  python -m streamlit run app.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path
import urllib.request

import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.fl_demo import FLConfig, run_federated_simulation  # noqa: E402
from src.gradcam import overlay_heatmap  # noqa: E402
from src.inference import (  # noqa: E402
    DISCLAIMER,
    IMG_SIZE,
    build_report,
    run_inference,
    sorted_probabilities,
)
from src.model import CLASS_FULL_NAMES, CLASS_NAMES, load_model  # noqa: E402

st.set_page_config(page_title="DermaFedNet", page_icon="🩺", layout="wide")

WEIGHT_CANDIDATES = ["weights/final_model.pt", "weights/best_dermafednet_global.pth"]
WEIGHTS_URL = "https://huggingface.co/Sakhawat025/dermafednet-weights/resolve/main/best_dermafednet_global.pth"
SAMPLES_DIR = BASE_DIR / "samples"
AUTO = "Auto (Predicted)"
NO_SAMPLE = "None"
DISPLAY_WIDTH = 360



# --------------------------------------------------------------------------- helpers
def default_weights() -> str:
    for cand in WEIGHT_CANDIDATES:
        if (BASE_DIR / cand).is_file():
            return cand
    return WEIGHT_CANDIDATES[0]


def resolve_path(text: str) -> Path:
    p = Path(text.strip().strip('"')).expanduser()
    if p.is_absolute():
        return p
    return (BASE_DIR / p) if (BASE_DIR / p).exists() else (Path.cwd() / p)


def list_samples() -> list:
    if not SAMPLES_DIR.is_dir():
        return []
    exts = {".jpg", ".jpeg", ".png"}
    return sorted(f.name for f in SAMPLES_DIR.iterdir() if f.suffix.lower() in exts)


@st.cache_resource(show_spinner="Loading DermaFedNet weights (first load can take ~20-30 s)...")
def get_model(path: str, mtime: float):
    return load_model(path, device="cpu")


@st.cache_data(show_spinner="Running inference + Grad-CAM...", max_entries=16)
def cached_predict(_model, img_bytes: bytes, target_idx: int, weights_key: str):
    image = Image.open(io.BytesIO(img_bytes))
    return run_inference(_model, image, None if target_idx < 0 else target_idx)


def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)

@st.cache_resource(show_spinner="Downloading model weights (~366 MB, first run only)...")
def ensure_weights(url: str, dest: str) -> str:
    p = Path(dest)
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(p)
    return str(p)


_dest = BASE_DIR / "weights" / "best_dermafednet_global.pth"
if WEIGHTS_URL and not any((BASE_DIR / c).is_file() for c in WEIGHT_CANDIDATES):
    try:
        ensure_weights(WEIGHTS_URL, str(_dest))
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not download weights: {exc}")


# --------------------------------------------------------------------------- header
st.title("🩺 DermaFedNet")
st.caption("Privacy-Preserving Skin Lesion Diagnosis & Grad-CAM Explainable AI (ISIC 2019, 8 classes)")
st.warning(f"**Disclaimer:** {DISCLAIMER}")

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Controls")
    weights_text = st.text_input("Weights path", value=default_weights(),
                                 help="Defaults to weights/final_model.pt, or weights/best_dermafednet_global.pth if present.")
    weights_path = resolve_path(weights_text)
    if weights_path.is_file():
        st.caption(f"✅ Found ({weights_path.stat().st_size / 1e6:.0f} MB)")
    else:
        st.caption("❌ File not found")

    opacity = st.slider("Grad-CAM overlay opacity", 0.0, 1.0, 0.45, 0.05)
    target_label = st.selectbox(
        "Grad-CAM target class",
        [AUTO] + CLASS_NAMES,
        format_func=lambda c: c if c == AUTO else f"{c} - {CLASS_FULL_NAMES[c]}",
    )
    samples = list_samples()
    sample_choice = NO_SAMPLE
    if samples:
        sample_choice = st.selectbox("Sample image", [NO_SAMPLE] + samples,
                                     help="Used only when no image is uploaded.")
    else:
        st.caption("No sample images found (optional: add JPG/PNG files to `samples/`).")

# --------------------------------------------------------------------------- tabs
tab_diag, tab_fl, tab_about = st.tabs(["Diagnosis & Grad-CAM", "Federated Learning Demo", "About"])


def render_diagnosis() -> None:
    uploaded = st.file_uploader("Upload a skin lesion image (JPG or PNG)", type=["jpg", "jpeg", "png"])
    img_bytes, source_name = None, ""
    if uploaded is not None:
        img_bytes, source_name = uploaded.getvalue(), uploaded.name
    elif sample_choice != NO_SAMPLE:
        img_bytes, source_name = (SAMPLES_DIR / sample_choice).read_bytes(), sample_choice

    if img_bytes is None:
        st.info("Upload an image (or pick a sample in the sidebar) to see the prediction and Grad-CAM heatmap.")
        return
    if not weights_path.is_file():
        st.error(f"Weights file not found: `{weights_path}`. Put `final_model.pt` in the `weights/` folder "
                 "or fix the path in the sidebar.")
        return
    try:
        Image.open(io.BytesIO(img_bytes)).verify()
    except Exception:
        st.error("Could not read this file as an image. Please upload a valid JPG or PNG.")
        return
    try:
        model, report = get_model(str(weights_path), weights_path.stat().st_mtime)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Failed to load weights: {exc}")
        return

    with st.sidebar.expander("Checkpoint load report"):
        if report["ok"]:
            st.success(f"{report['num_checkpoint_keys']}/{report['num_model_keys']} keys matched "
                       f"(source: {report['source']}).")
        else:
            st.warning(f"Missing: {len(report['missing_keys'])}, unexpected: {len(report['unexpected_keys'])}, "
                       f"shape mismatches: {len(report['shape_mismatches'])}")
            for k in report["missing_keys"][:10] + report["unexpected_keys"][:10]:
                st.code(k)
        for note in report["notes"]:
            st.caption(note)

    target_idx = -1 if target_label == AUTO else CLASS_NAMES.index(target_label)
    try:
        pred = cached_predict(model, img_bytes, target_idx, f"{weights_path}|{weights_path.stat().st_mtime}")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Inference failed: {exc}")
        return

    overlay = overlay_heatmap(pred.rgb, pred.cam, opacity)
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader(f"Input Image ({IMG_SIZE}x{IMG_SIZE} RGB)")
        st.image(pred.rgb, width=DISPLAY_WIDTH)
    with col_b:
        st.subheader("CBAM Grad-CAM Overlay")
        st.image(overlay, width=DISPLAY_WIDTH)
        st.caption(f"Target class: **{pred.target_name}** - {CLASS_FULL_NAMES[pred.target_name]}")
        if pred.cam_fallback:
            st.caption("ReLU map was empty for this class; showing the min-max normalised raw map instead.")

    st.divider()
    st.subheader("Prediction Summary")
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Class", pred.pred_name)
    m2.metric("Lesion Name", pred.pred_full_name)
    m3.metric("Confidence", f"{pred.confidence * 100:.2f}%")
    if pred.confidence < 0.5:
        st.info("Low confidence: the probability mass is spread over several classes. Treat this result with extra caution.")

    st.subheader("Class Probabilities")
    for name, full, p in sorted_probabilities(pred.probs):
        st.progress(min(max(p, 0.0), 1.0), text=f"**{name}** - {full}: {p * 100:.2f}%")

    st.download_button(
        "⬇️ Download summary report (.txt)",
        data=build_report(pred, source_name, weights_path.name, opacity),
        file_name="dermafednet_summary.txt",
        mime="text/plain",
    )


def render_fl() -> None:
    st.subheader("Secure Federated Averaging - local simulation")
    st.write(
        "Several simulated hospitals train a small classifier on their own (non-IID) synthetic data. "
        "Only **masked** updates are sent to the server. Pairwise masks (+m for one client, -m for its "
        "partner) sum to zero, so the server recovers the exact FedAvg result without seeing any single "
        "client's update. Runs in well under a second on CPU."
    )
    c1, c2, c3, c4 = st.columns(4)
    n_clients = c1.slider("Clients", 2, 8, 4)
    rounds = c2.slider("Rounds", 1, 15, 5)
    epochs = c3.slider("Local epochs", 1, 5, 2)
    seed = int(c4.number_input("Seed", min_value=0, max_value=10_000, value=7, step=1))

    if st.button("▶ Run simulation", type="primary"):
        bar = st.progress(0.0, text="Starting...")
        cfg = FLConfig(n_clients=n_clients, rounds=rounds, local_epochs=epochs, seed=seed)
        st.session_state["fl_result"] = run_federated_simulation(
            cfg, progress=lambda r, total: bar.progress(r / total, text=f"Round {r}/{total}")
        )
        bar.empty()

    res = st.session_state.get("fl_result")
    if not res:
        st.info("Press **Run simulation** to start.")
        return

    rows = res["rounds"]
    last = rows[-1]
    worst = max(r["mask_residual"] for r in rows)
    if res["all_cancelled"]:
        st.success(f"✅ Mask cancellation OK in all {len(rows)} rounds (max |Σ masks| = {worst:.1e}; "
                   "secure aggregate equals plain FedAvg).")
    else:
        st.error("❌ Masks did not cancel in at least one round.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Initial accuracy", f"{res['initial']['acc'] * 100:.1f}%")
    k2.metric("Final global accuracy", f"{last['global_acc'] * 100:.1f}%",
              delta=f"{(last['global_acc'] - res['initial']['acc']) * 100:+.1f} pts")
    k3.metric("Final global loss", f"{last['global_loss']:.3f}")
    k4.metric("Model size", f"{res['num_params']} params")
    st.caption("Client dataset sizes: " + ", ".join(f"C{i + 1}={n}" for i, n in enumerate(res["client_sizes"])))

    st.markdown("#### Round-by-round metrics")
    table = md_table(
        ["Round", "Client loss", "Global loss", "Global acc", "Mask strength", "Max residual", "Status"],
        [
            (
                r["round"],
                f"{r['client_loss']:.3f}",
                f"{r['global_loss']:.3f}",
                f"{r['global_acc'] * 100:.1f}%",
                f"{r['mask_magnitude']:.2f}",
                f"{max(r['mask_residual'], r['agg_vs_plain']):.1e}",
                "✅ Cancelled" if r["masks_cancelled"] else "❌ Failed",
            )
            for r in rows
        ],
    )
    st.markdown(table)
    st.caption(
        "Client loss: average local training loss. "
        "Global loss / acc: aggregated model on a held-out test set. "
        "Mask strength: how much the masks change each client's upload (higher = better hidden). "
        "Max residual: largest leftover after summing masked updates (about 1e-16 means exact cancellation)."
    )


def render_about() -> None:
    st.markdown(
        """
**Model:** ConvNeXt V2-Base backbone → LayerNorm → CBAM (channel + spatial attention) → dual-branch
representation (GeM pooling ⊕ Spatial Transformer Encoder over the 8×8 token grid) → MLP head → 8 classes.

**Preprocessing:** RGB, 256×256 resize, ImageNet normalization, single-view inference, softmax probabilities.

**Explainability:** Grad-CAM is computed on the CBAM output feature map for the selected class.

**Classes:**
"""
    )
    st.markdown(md_table(["Code", "Diagnosis"], [(c, CLASS_FULL_NAMES[c]) for c in CLASS_NAMES]))
    st.markdown(f"\n**Important:** {DISCLAIMER}")


with tab_diag:
    render_diagnosis()
with tab_fl:
    render_fl()
with tab_about:
    render_about()