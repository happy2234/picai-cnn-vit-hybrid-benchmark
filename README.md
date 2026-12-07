# csPCa detection from bpMRI: CNN vs Vision Transformer vs Hybrid (PI-CAI)

Implementation of the benchmark in *"Clinically Significant Prostate Cancer Detection from Biparametric MRI Using CNN,
Vision Transformer, and Hybrid Architectures"*: ResNet-50, EfficientNet-B3, ViT-B/16, Swin-T and a hybrid
CNN–Transformer (ResNet-18 + DeiT-Tiny, cross-attention fusion), trained under one shared protocol on the
[PI-CAI](https://pi-cai.grand-challenge.org/) Public Training & Development set (1,500 bpMRI studies, T2w + ADC + HBV).

## Run it

| Where | How |
|---|---|
| **Modal** (fastest; nothing to keep open) | Open `start_on_modal.ipynb` in Colab and run its 4 cells (works from a phone), or on your computer: `pip install modal`, `python -m modal setup`, then in this repo folder `modal run --detach modal_app.py`. You can close the terminal. Watch it at modal.com/apps. When it finishes: `modal volume get picai-benchmark results.zip .` If it ever stops, run the same command again; it continues. Uses 32 CPU cores for preprocessing and an A100 for training (`PICAI_GPU=T4` for a cheaper, slower run); rough estimate a few hours and ~US$10–15 of Modal's monthly free credit. |
| **Kaggle** | Import `run_on_kaggle.ipynb` (File → Import Notebook). Right panel: **GPU T4 x2**, **Internet On**. **Add Input → Your Work → Notebooks →** any earlier version with preprocessed data. **Save & Run All**. After ~1 min every SETUP CHECK line must be `[OK]`. When the session stops (~11 h), attach this notebook's latest output and Save & Run All again, until `ALL 25 RUNS COMPLETE`. No API key needed. |
| **Google Colab** | [Open `run_on_colab.ipynb` in Colab](https://colab.research.google.com/github/happy2234/picai-cnn-vit-hybrid-benchmark/blob/main/run_on_colab.ipynb). CPU runtime for preprocessing (saves GPU quota), then **T4 GPU** for training. **Run all**, allow Google Drive; progress is kept in `MyDrive/picai_benchmark` (~6 GB). Keep the tab open; after a disconnect, Run all again. |
| Any GPU machine | `pip install torch timm SimpleITK scikit-learn scipy pandas matplotlib` then `PICAI_DRIVE=/path/for/results python picai_benchmark.py`. |

The launchers always pull the latest code from this repo. `PICAI_DEBUG=1` (or `modal run modal_app.py --debug`) runs the whole
pipeline on a small synthetic dataset in a few minutes — a smoke test.

## What it does

1. Downloads PI-CAI images (Zenodo 6624726, 5 zips) and `picai_labels`.
2. Preprocessing per study: N4 bias correction (T2w), rigid HBV→T2w registration (applied to ADC),
   0.5 mm in-plane resampling, gland crop (PI-CAI AI whole-gland masks), z-score within the gland, 224×224 slices,
   slice labels from the csPCa lesion delineations.
3. Five patient-grouped stratified folds, fixed for every backbone; 15 % inner-validation split per fold.
4. Training: head-only warm-up → end-to-end fine-tuning with discriminative LRs, AdamW + cosine, class-weighted CE,
   gradient clipping, AMP, GPU augmentation, early stopping on inner-validation AUROC.
5. Patient score = mean of the top-3 slice probabilities; per-model, per-fold Youden threshold from inner validation.
6. Metrics from the confusion matrix (accuracy, precision, sensitivity, specificity, F1, weighted F1, AUROC, MCC,
   Cohen's κ), bootstrap 95 % CIs, DeLong (Holm) and McNemar tests, Figures 1–7.

Output: `picai_benchmark/results.zip` (tables, figures, per-run predictions).

## Notes

* Compute: preprocessing ≈ 12 h CPU (≈ 25 s/study on Kaggle), training ≈ 8 h on a T4. Everything is resumable.
* Data: PI-CAI is CC BY-NC 4.0 and is downloaded from its official sources at run time; no data is stored here.
