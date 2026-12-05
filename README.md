---
title: DermaFedNet
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.40.0
app_file: app.py
pinned: false
---

# DermaFedNet: Privacy-Preserving Skin Lesion Diagnosis & Grad-CAM XAI

> **Disclaimer:** research / educational demo only. Not a medical device, not a medical diagnosis.

ISIC 2019, 8 classes: `AK, BCC, BKL, DF, MEL, NV, SCC, VASC`.
Model: ConvNeXt V2-Base → LayerNorm → CBAM → GeM ⊕ Spatial Transformer → MLP head (8 classes).
Inference: RGB, 256×256, ImageNet normalization, single view, softmax, CBAM Grad-CAM overlay.

## Project structure
```
app.py            Streamlit UI
src/model.py      Architecture (pure PyTorch, no timm) + checkpoint loader
src/gradcam.py    CBAM Grad-CAM + overlay (no matplotlib/OpenCV)
src/inference.py  Preprocessing, prediction, report
src/fl_demo.py    Secure FedAvg simulation (NumPy only)
weights/          put final_model.pt here
samples/          optional JPG/PNG demo images
```

## Run locally (Windows / Linux / macOS)
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
mkdir weights                     # then copy final_model.pt into weights/
python -m streamlit run app.py
```
CPU-only PyTorch (much smaller download):
`pip install torch --index-url https://download.pytorch.org/whl/cpu`

## Checkpoint compatibility
`final_model.pt` is a raw `state_dict` (420 keys). `load_model()` also accepts wrappers
(`state_dict`, `model_state_dict`, `model`, `net`) and `module.` prefixes, and returns a report
(missing / unexpected keys, shape mismatches) shown in the sidebar. For `final_model.pt`:
**420/420 keys matched, 0 missing, 0 unexpected, 0 shape mismatches.**

### Things the weights cannot reveal
Parameter shapes are identical for several settings, so these are assumptions in `ModelConfig`:

| Setting | Default | Env override |
|---|---|---|
| Transformer heads | 6 | `DERMA_NHEAD` (try 8 or 12) |
| Transformer activation | gelu | `DERMA_TF_ACT` (`relu`) |
| Pre-norm transformer | on | `DERMA_TF_NORM_FIRST=0` |
| Head activation | gelu | `DERMA_HEAD_ACT` (`relu`, `silu`) |

Check them once against your training code: run a few validation images and compare with the
logits from your original notebook. Mismatching settings still load, but predictions would differ.

## Deploy on Hugging Face Spaces (Streamlit SDK)
1. Create a Space → SDK **Streamlit**; push this repo (the YAML header above is the Space config).
2. Weights are ~365 MB: remove the `weights/*.pt` lines from `.gitignore`, then
   `git lfs install && git lfs track "weights/*.pt"` and commit `.gitattributes` + the weights.
3. The free CPU tier is enough: single-view inference takes about 1 s per image after the first load.

## Notes
* Grad-CAM runs on the CBAM output; the backbone is not back-propagated, so it is fast and memory-light.
  If the ReLU'd map is empty for a class, a min-max normalised raw map is shown and flagged.
* The app code never imports pandas (tables are rendered as Markdown). Streamlit itself lists pandas
  as its own dependency, so pip may still install it.
* FL demo: synthetic non-IID data, tiny softmax model, pairwise zero-sum masks; educational simplification
  of real secure aggregation (no key agreement or dropout handling).