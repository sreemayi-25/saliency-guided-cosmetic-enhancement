# 🎯 Saliency-Guided Adaptive Cosmetic Enhancement

Control **which face stands out** in a group photo. The pipeline predicts visual attention for every face, picks a target, recommends a lipstick shade from skin tone and undertone, applies subtle makeup, and re-measures attention to verify the effect.

B.Tech capstone, **SRM University-AP** (May 2026), supervised by **Prof. Dr. Ravi Kant Kumar**.

## Pipeline

```
Group photo → Face detection (MediaPipe) + segmentation (SAM)
            → Face parsing (BiSeNet) → skin tone / undertone
            → Saliency (U²-Net) → per-face attention + prominence
            → Perceptual features → XGBoost lipstick recommendation (Top-3)
            → LAB lipstick blend, blush, eye + skin enhancement → compositing
            → Attention re-evaluation (before vs after) → narrative explanation (Groq LLM)
```

## Notebooks

| Notebook | What it does |
|---|---|
| `01_face_detection_segmentation` | Multi-face detection, face/neck extraction |
| `02_skin_tone_undertone` | BiSeNet parsing, skin clustering, undertone (warm/cool/neutral) |
| `03_saliency_attention` | U²-Net saliency, face-level attention, relative prominence |
| `04_perceptual_features` | Contrast, saturation, sharpness, position features |
| `05_cosmetic_enhancement` | Shade recommendation and makeup application |
| `06_module6` | TODO: one-line description |
| `07_full_pipeline` | **Start here**: end-to-end run on a group photo |
| `08_lipstick_recommendation_model` | Trains and compares the shade classifiers |
| `09_perceptual_study_analysis` | Analysis of the 50-respondent user study |

## Results

| Evaluation | Result |
|---|---|
| Lipstick recommender (XGBoost, 1,006 samples) | 99% Top-1, 100% Top-3, 98.4% ± 1.0 CV |
| Agreement with industry shade guidelines | 95.2% Top-1, 99.5% Top-3 |
| Real pipeline outputs | 55.7% Top-1, 100% Top-3 (shade choice is subjective) |
| Saliency gain (54 group photos) | median +4.0%, positive in 59.8% of cases |
| User study (50 people, 500 responses) | enhanced face chosen 71.8% vs 52.2% baseline (+19.6 pp) |
| Colour accuracy (ΔE2000) | 9.90 vs 21.30 (random) and 46.17 (naive) |

## Setup

```bash
git clone https://github.com/<your-username>/saliency-guided-cosmetic-enhancement.git
cd saliency-guided-cosmetic-enhancement
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Download the model weights listed in [`models/README.md`](models/README.md). For the narrative step, set `export GROQ_API_KEY=<your key>`. Runs on **CPU** (about 90–150 s per image with 4–6 faces).

## Data

Not included. The recommender was trained on a subset of the Celebrity Face Image Dataset (Kaggle), and evaluation used 54 open-licence group photos (Pexels, Flickr30K, CrowdHuman, WIDER FACE and others).

## Limitations

- Saliency is a proxy for attention, and small or off-centre faces get low scores.
- The shade dataset is small, imbalanced and partly synthetic.
- Segmentation can fail with glasses or low-resolution faces.
- One target face per run.

## Responsible use

This tool edits real people's faces. Use it only on photos you have the right to edit, and be open about edits when sharing.

## Authors

Sreemayi Billa · Chiratanagalla Venkata Joshith, supervised by Prof. Dr. Ravi Kant Kumar, Dept. of CSE, SRM University-AP.

## Acknowledgements

MediaPipe, BiSeNet (face-parsing.PyTorch), U²-Net, Segment Anything, XGBoost.
