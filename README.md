# csPCa detection from bpMRI: CNN vs Vision Transformer vs Hybrid (PI-CAI)

Implementation of the benchmark in *"Clinically Significant Prostate Cancer Detection from Biparametric MRI Using CNN,
Vision Transformer, and Hybrid Architectures"*: ResNet-50, EfficientNet-B3, ViT-B/16, Swin-T and a hybrid
CNN–Transformer (ResNet-18 + DeiT-Tiny, cross-attention fusion), trained under one shared protocol on the
[PI-CAI](https://pi-cai.grand-challenge.org/) Public Training & Development set (1,500 bpMRI studies, T2w + ADC + HBV).

## Run it

| Where | How |
|---|---|
| **Google Colab** | [Open `run_on_colab.ipynb` in Colab](https://colab.research.google.com/github/happy2234/picai-cnn-vit-hybrid-benchmark/blob/main/run_on_colab.ipynb) → Runtime → Change runtime type → **T4 GPU** → **Run all** → allow Google Drive. Progress is kept in `MyDrive/picai_benchmark` (needs ~6 GB free), so after a disconnect you just **Run all** again. |
| **Kaggle** | New notebook → File → Import Notebook → paste the URL of `run_on_kaggle.ipynb` from this repo (or copy its two cells). Right panel: **GPU T4 x2**, **Internet On** → **Save & Run All**. From the 2nd session: **Add Input → Your Work → Notebooks →** this notebook, then Save & Run All again. Optional: add secrets `KAGGLE_USERNAME` + `KAGGLE_KEY` and it restarts itself (see the notebook header). |
| Anywhere else (GPU machine) | `pip install timm SimpleITK scikit-learn pandas matplotlib scipy` then `python picai_benchmark.py` (set `PICAI_DRIVE=/path/for/results`). |

The launchers always pull the latest code from this repo. The first lines of the log are a **SETUP CHECK**; if
the GPU line says `[!!]`, stop and turn the GPU on.

`PICAI_DEBUG=1` runs the whole pipeline on a small synthetic dataset in a few minutes (no download, no GPU) — a smoke test.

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
