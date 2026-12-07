# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
#   accelerator: GPU
#   colab:
#     gpuType: T4
# ---

# %% [markdown]
# # csPCa detection from bpMRI — CNN vs ViT vs Hybrid benchmark (PI-CAI)
#
# Implementation for *"Clinically Significant Prostate Cancer Detection from Biparametric MRI Using CNN,
# Vision Transformer, and Hybrid Architectures"*.
#
# **What this notebook does**, end to end:
#
# 1. Downloads the PI-CAI Public Training & Development images (Zenodo 6624726) and the `picai_labels` repo.
# 2. Preprocesses every study: N4 bias correction (T2w), rigid ADC/HBV → T2w registration, resampling to
#    0.5 mm in-plane, gland crop from the PI-CAI whole-gland masks, z-score normalisation inside the gland,
#    224×224 slices. Cached to Google Drive so it only runs once.
# 3. Builds 5 patient-level stratified folds (fixed, reused by every backbone).
# 4. Fine-tunes ResNet-50, EfficientNet-B3, ViT-B/16, Swin-T and a hybrid CNN–Transformer (cross-attention) with
#    a head-only warm-up followed by end-to-end discriminative-LR fine-tuning (AdamW + cosine, class-weighted CE,
#    gradient clipping, early stopping on inner-validation AUROC).
# 5. Scores every gland slice and pools to one score per patient (mean of the top-k slice probabilities).
# 6. Picks a per-model, per-fold Youden threshold on the inner-validation split (never on the test fold).
# 7. Reports accuracy, precision, sensitivity, specificity, F1, weighted F1, AUROC, MCC, Cohen's κ
#    (sensitivity and specificity computed independently from the confusion matrix), bootstrap 95% CIs,
#    pairwise DeLong tests (Holm-corrected) and McNemar's test for the top two models.
# 8. Regenerates Figures 1–5 of the paper plus ROC curves and confusion matrices.
#
# ### How to run on Kaggle (recommended — free, ~30 GPU-h/week) — fully automatic
# **One-time setup**
# 1. Kaggle → your profile → **Settings → API → Create New Token** (downloads `kaggle.json`).
# 2. In this notebook: **Add-ons → Secrets → Add secret** twice: `KAGGLE_USERNAME` and `KAGGLE_KEY` with the two values
#    from `kaggle.json`. Make sure both are ticked (attached) for this notebook.
# 3. **Settings** (right panel): *Accelerator* → **GPU T4 x2**; *Internet* → **On**.
# 4. (Only if you already have a finished version with preprocessed data) **Add Input → Your Work → Notebooks →**
#    that version, so preprocessing isn't repeated.
#
# **Run:** **Save Version → Save & Run All (Commit)**, then close the browser. Each session saves its progress to three
# private datasets of yours (`picai-benchmark-results`, `-cache`, `-auth`) after every finished run, stops before the
# 12-hour limit, and starts the next session by itself. It stops when the log says `ALL 25 RUNS COMPLETE`
# (or after `MAX_SESSIONS`, or if two sessions in a row make no progress). Watch it under **Your Work → Code**.
# The final version's **Output** tab has `picai_benchmark/results.zip`.
#
# If anything goes wrong with the automatic restart, nothing is lost: just click **Save & Run All** again yourself.
#
# ### How to run on Colab
# Runtime → Change runtime type → **T4 GPU**. Then *Run all*. Everything is saved to Google Drive; if Colab
# disconnects, *Run all* again and it resumes.
#
# **Quick check first:** set `DEBUG = True` in the config cell to run the whole pipeline in a few minutes on a small
# synthetic dataset (no download, no GPU needed). Switch back to `False` for the real experiment.

# %% [markdown]
# ## 0. Setup

# %%
import sys, os, subprocess, time
from pathlib import Path
SESSION_START = time.time()
IN_COLAB = 'google.colab' in sys.modules
KAGGLE_ROOT = Path(os.environ.get('PICAI_KAGGLE_ROOT', '/kaggle'))      # env override only used for local testing
IN_KAGGLE = (KAGGLE_ROOT / 'working').is_dir()
try:
    import timm, SimpleITK                                                # preinstalled on Kaggle except SimpleITK
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'timm>=1.0', 'SimpleITK'], check=True)

# %%
import os, json, time, math, glob, shutil, random, warnings, zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from scipy.stats import norm, binomtest
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (roc_auc_score, roc_curve, f1_score, matthews_corrcoef,
                             cohen_kappa_score, recall_score)
import matplotlib
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore', category=UserWarning)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('torch', torch.__version__, '| timm', timm.__version__, '| SimpleITK', sitk.Version_VersionString(),
      '| device', DEVICE, torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '')

# %% [markdown]
# ## 1. Configuration
# Everything you might want to change is here. The values below are the ones used for the paper; if you change
# any of them, update Section 2 of the paper to match.

# %%
DEBUG = False          # True = small synthetic dataset, runs in minutes on CPU (pipeline smoke test)
DEBUG = DEBUG or os.environ.get('PICAI_DEBUG') == '1'

if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    WORK = Path('/content/picai_work')                                  # fast local disk (temporary)
    DRIVE = Path('/content/drive/MyDrive/picai_benchmark')              # persistent
elif IN_KAGGLE:
    WORK = Path(os.environ.get('PICAI_WORK', '/tmp/picai_work'))        # local scratch (not saved)
    DRIVE = KAGGLE_ROOT / 'working' / 'picai_benchmark'                # saved as the version's output
else:
    WORK = Path(os.environ.get('PICAI_WORK', './picai_work')).resolve()
    DRIVE = Path(os.environ.get('PICAI_DRIVE', './picai_drive')).resolve()
DRIVE_BASE = DRIVE
if DEBUG:
    WORK, DRIVE = WORK / 'debug', DRIVE / 'debug'

# Kaggle: stop starting new work when the session gets close to Kaggle's 12 h limit, so the version always
# finishes cleanly and its output (everything done so far) is saved.
SESSION_BUDGET_H = 11.0 if IN_KAGGLE else None
if os.environ.get('PICAI_BUDGET_H'): SESSION_BUDGET_H = float(os.environ['PICAI_BUDGET_H'])   # testing only
RESERVE_MIN = 20          # kept free at the end for evaluation, figures and saving
def minutes_left():
    return float('inf') if SESSION_BUDGET_H is None else SESSION_BUDGET_H * 60 - (time.time() - SESSION_START) / 60
class OutOfTime(Exception):
    pass

RAW_DIR     = WORK / 'raw'              # unzipped .mha (deleted after each zip is preprocessed)
LABELS_DIR  = WORK / 'picai_labels'     # git clone of DIAGNijmegen/picai_labels
CACHE_DIR   = DRIVE / 'cache'           # preprocessed cases (.npz + .json), persistent
RESULTS_DIR = DRIVE / 'results'         # per-run predictions, tables, figures
for d in (WORK, RAW_DIR, CACHE_DIR, RESULTS_DIR / 'runs', RESULTS_DIR / 'figures', RESULTS_DIR / 'tables'):
    d.mkdir(parents=True, exist_ok=True)

ZENODO_URL = 'https://zenodo.org/records/6624726/files/picai_public_images_fold{}.zip?download=1'
LABELS_GIT = 'https://github.com/DIAGNijmegen/picai_labels.git'

# --- preprocessing ---
IMG_SIZE         = 224      # native input size of all five backbones' pretraining
INPLANE_SPACING  = 0.5      # mm; slice thickness is kept at the T2w value
CROP_MARGIN_MM   = 10.0     # margin around the gland bounding box
MIN_GLAND_FRAC   = 0.05     # keep slices whose gland area >= 5% of the largest gland slice
LESION_MIN_PIX   = 10       # a slice is lesion-positive if it has >= this many lesion pixels
DO_N4            = True
DO_REGISTRATION  = True     # rigid (Euler3D, Mattes MI) HBV->T2w; same transform applied to ADC
N_PREP_WORKERS   = os.cpu_count() or 2

# --- cross-validation ---
SEED            = 42
N_FOLDS         = 5
INNER_VAL_FRAC  = 0.15      # patient-grouped split of each training fold: early stopping + Youden threshold
TOPK            = 3         # patient score = mean of the top-k slice probabilities

# --- training (shared by all backbones; only the LR pair differs) ---
BATCH_SIZE      = 32
WARMUP_EPOCHS   = 1         # stage 1: backbone frozen, head only
MAX_EPOCHS      = 20        # stage 2: end-to-end, cosine schedule over this many epochs
PATIENCE        = 4         # early stopping on inner-val AUROC
WEIGHT_DECAY    = 0.05
GRAD_CLIP       = 1.0
NUM_WORKERS     = 2
MAX_STEPS_PER_EPOCH = None  # None = full pass over the training slices
PRETRAINED      = True      # ImageNet weights
SAVE_CHECKPOINTS = ['Swin-T']   # models whose fold weights are kept (needed later as the fusion encoder)

# backbone/head learning-rate pairs (discriminative fine-tuning)
MODELS = {
    'ResNet-50':              dict(timm='resnet50.tv_in1k',                           family='CNN',         lr_bb=1e-4, lr_head=1e-3),
    'EfficientNet-B3':        dict(timm='efficientnet_b3.ra2_in1k',                   family='CNN',         lr_bb=1e-4, lr_head=1e-3),
    'ViT-B/16':               dict(timm='vit_base_patch16_224.augreg2_in21k_ft_in1k', family='Transformer', lr_bb=2e-5, lr_head=1e-3),
    'Swin-T':                 dict(timm='swin_tiny_patch4_window7_224.ms_in1k',       family='Transformer', lr_bb=5e-5, lr_head=1e-3),
    'Hybrid CNN–Transformer': dict(timm=None,                                         family='Hybrid',      lr_bb=5e-5, lr_head=5e-4, fusion_dropout=0.1),
}

if DEBUG:   # tiny settings so the full pipeline runs on a CPU in minutes
    N_DEBUG_CASES, BATCH_SIZE, WARMUP_EPOCHS, MAX_EPOCHS, PATIENCE = 40, 8, 1, 2, 2
    MAX_STEPS_PER_EPOCH, NUM_WORKERS, PRETRAINED = 3, 0, False
    DO_REGISTRATION = True

def slug(name):
    return ''.join(c if c.isalnum() else '_' for c in name).strip('_')

def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

json.dump({k: (str(v) if isinstance(v, Path) else v) for k, v in globals().items()
           if k.isupper() and isinstance(v, (int, float, str, bool, dict, list, Path, type(None)))},
          open(RESULTS_DIR / 'config.json', 'w'), indent=1, default=str)
print('DEBUG =', DEBUG, '| results ->', RESULTS_DIR)

# %% [markdown]
# ### Kaggle: auto-continue (saves progress to your private datasets and starts the next session by itself)
# Needs, once: Kaggle **Settings → API → Create New Token**, then in this notebook **Add-ons → Secrets** add
# `KAGGLE_USERNAME` and `KAGGLE_KEY` (the two values in the downloaded `kaggle.json`; tick both for this notebook).
# On the first run the notebook copies them into a private dataset `picai-benchmark-auth`, because Kaggle does not
# pass UI secrets to runs started through the API. Delete that dataset (and expire the token) when the project is done.

# %%
AUTO_CONTINUE  = False            # Kaggle only. True = save to your datasets + restart itself (needs API secrets)
MAX_SESSIONS   = 10               # hard stop for the automatic chain
NOTEBOOK_SLUG  = ''               # e.g. 'picai-cnn-vit-hybrid-benchmark'; empty = found automatically
ACCELERATOR    = 'NvidiaTeslaT4'  # T4 x2 (current PyTorch no longer supports the older P100)
DS_RESULTS, DS_CACHE, DS_AUTH = 'picai-benchmark-results', 'picai-benchmark-cache', 'picai-benchmark-auth'
IS_BATCH = os.environ.get('KAGGLE_KERNEL_RUN_TYPE', '') == 'Batch'      # 'Save & Run All' (not the interactive editor)
STATE_TMP = WORK / '_state'
STATE_FILE = RESULTS_DIR / '_state.json'

def kcli(*args, timeout=3600):
    try:
        r = subprocess.run(['kaggle', *map(str, args)], capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        return 1, repr(e)

def setup_kaggle_auth():
    user, key, tok = (os.environ.get(k) for k in ('KAGGLE_USERNAME', 'KAGGLE_KEY', 'KAGGLE_API_TOKEN'))
    src = 'environment'
    if not (user and (key or tok)):
        try:
            from kaggle_secrets import UserSecretsClient
            sc = UserSecretsClient()
            def get(n):
                try: return sc.get_secret(n)
                except Exception: return None
            user, key, tok = user or get('KAGGLE_USERNAME'), key or get('KAGGLE_KEY'), tok or get('KAGGLE_API_TOKEN')
            src = 'notebook secrets'
        except ImportError:
            pass
    if not (user and (key or tok)):
        for p in KAGGLE_ROOT.glob('input/**/picai_auth.json'):
            d = json.load(open(p)); user, key, tok = d.get('username'), d.get('key'), d.get('api_token'); src = str(p); break
    if not (user and (key or tok)):
        return None
    os.environ['KAGGLE_USERNAME'] = user
    if key: os.environ['KAGGLE_KEY'] = key
    if tok: os.environ['KAGGLE_API_TOKEN'] = tok
    if key:
        kd = Path.home() / '.kaggle'; kd.mkdir(exist_ok=True)
        (kd / 'kaggle.json').write_text(json.dumps({'username': user, 'key': key})); os.chmod(kd / 'kaggle.json', 0o600)
    print('Kaggle API credentials from', src)
    return dict(username=user, key=key, api_token=tok)

def ds_id(name):
    return f"{KAGGLE_USER}/{name}{'-debug' if DEBUG else ''}"

def ds_status(name):
    rc, out = kcli('datasets', 'status', ds_id(name), timeout=120)
    return out.lower() if rc == 0 else None

def ds_wait_ready(name, max_min=30):
    t0 = time.time()
    while time.time() - t0 < max_min * 60:
        s = ds_status(name)
        if s and 'ready' in s: return True
        if s and 'error' in s: return False
        time.sleep(20)
    return False

def ds_upload(name, files, title):
    d = STATE_TMP / name
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    for f in files: shutil.move(str(f), d / Path(f).name)
    json.dump({'title': title, 'id': ds_id(name), 'licenses': [{'name': 'CC0-1.0'}]}, open(d / 'dataset-metadata.json', 'w'))
    t0 = time.time()
    if ds_status(name) is None:
        rc, out = kcli('datasets', 'create', '-p', d, '-q')
    else:
        msg = f'session {STATE.get("session")} {time.strftime("%Y-%m-%d %H:%M")}'
        rc, out = kcli('datasets', 'version', '-p', d, '-m', msg, '-q', '-d')
        if rc: rc, out = kcli('datasets', 'version', '-p', d, '-m', msg, '-q')
    shutil.rmtree(d, ignore_errors=True)
    print(f'  [state] upload {ds_id(name)}: {"ok" if rc == 0 else "FAILED " + out[-300:]} ({time.time()-t0:.0f}s)')
    return rc == 0

def pack_tars(src_root, rel_dir, prefix, chunk_bytes=900e6, skip=()):
    """Pack DRIVE/<rel_dir> into uncompressed tar chunks (arcnames relative to DRIVE)."""
    import tarfile
    files = sorted(p for p in (src_root / rel_dir).rglob('*') if p.is_file() and not any(s in p.parts for s in skip))
    out, cur, size = [], None, 0
    STATE_TMP.mkdir(parents=True, exist_ok=True)
    for p in files:
        if cur is None or size > chunk_bytes:
            if cur: cur.close()
            path = STATE_TMP / f'{prefix}{len(out):02d}.tar'; out.append(path); cur = tarfile.open(path, 'w'); size = 0
        cur.add(p, arcname=str(p.relative_to(src_root))); size += p.stat().st_size
    if cur: cur.close()
    return out

def unpack_into(dl_dir, root, overwrite):
    """Restore a downloaded dataset into DRIVE: handles .tar files and (if Kaggle unpacked them) plain folders."""
    import tarfile
    n = 0
    for p in sorted(dl_dir.rglob('*')):
        if not p.is_file(): continue
        if p.suffix == '.tar':
            with tarfile.open(p) as tf:
                for m in tf.getmembers():
                    tgt = root / m.name
                    if m.isfile() and (overwrite or not tgt.exists()):
                        tgt.parent.mkdir(parents=True, exist_ok=True)
                        with tf.extractfile(m) as fsrc, open(tgt, 'wb') as fdst: shutil.copyfileobj(fsrc, fdst)
                        n += 1
        else:
            parts = p.relative_to(dl_dir).parts
            idx = next((i for i, x in enumerate(parts) if x in ('cache', 'results')), None)
            if idx is None: continue
            tgt = root.joinpath(*parts[idx:])
            if overwrite or not tgt.exists():
                tgt.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, tgt); n += 1
    return n

def n_cache_files():
    return sum(1 for p in CACHE_DIR.iterdir() if p.is_file())

def n_runs_done():
    return len([p for p in (RESULTS_DIR / 'runs').glob('*.json') if not p.name.startswith(('sweep', 'Hybrid_tuned'))])

def n_zips_done():
    return sum((CACHE_DIR / f'_done_images_fold{k}').exists() for k in range(5))

def save_state_file():
    json.dump(STATE, open(STATE_FILE, 'w'), indent=1)

def save_results_state():
    if not AUTO_OK: return
    save_state_file()
    ds_upload(DS_RESULTS, pack_tars(DRIVE, 'results', 'results_part', skip=('checkpoints',)), 'PICAI benchmark results')

def save_cache_state(force=False):
    """Upload the preprocessed cache if it changed since the last successful upload (~5 GB when complete)."""
    if not AUTO_OK: return
    n = n_cache_files()
    if not force and n == STATE.get('cache_files_uploaded', -1): return
    print(f'  [state] uploading preprocessed cache ({n} files) ...')
    if ds_upload(DS_CACHE, pack_tars(DRIVE, 'cache', 'cache_part'), 'PICAI benchmark cache'):
        STATE['cache_files_uploaded'] = n
        save_results_state()                     # records the new cache count

def restore_previous_output():
    """Merge EVERY attached previous output (Add Input -> Your Work -> Notebooks). Preprocessing is identical in all
    versions of this notebook, so studies preprocessed in different sessions can be combined."""
    cands = set()
    for pat in ('input/*/picai_benchmark', 'input/*/*/picai_benchmark', 'input/*/*/*/picai_benchmark',
                'input/*/*/*/*/picai_benchmark'):
        cands |= {p for p in KAGGLE_ROOT.glob(pat) if p.is_dir() and p.resolve() != DRIVE_BASE.resolve()}
    if not cands:
        print('no previous notebook output attached'); return 0
    total = 0
    for src in sorted(cands, key=lambda p: -sum(1 for _ in p.rglob('*'))):
        n = 0
        def copy_if_new(a, b):
            nonlocal n
            if not os.path.exists(b): shutil.copy2(a, b); n += 1
        shutil.copytree(src, DRIVE_BASE, dirs_exist_ok=True, copy_function=copy_if_new)
        zips = sorted(int(p.name[-1]) for p in src.rglob('_done_images_fold*'))
        print(f'restored {n} new files from {src}  (image zips done there: {zips})')
        total += 1
    return total

AUTO_OK, KAGGLE_USER = False, None
if IN_KAGGLE:
    restore_previous_output()
    if AUTO_CONTINUE:
        creds = setup_kaggle_auth()
        if creds is None:
            print('AUTO-CONTINUE OFF: no Kaggle API credentials (add KAGGLE_USERNAME and KAGGLE_KEY under Add-ons -> Secrets).')
        else:
            KAGGLE_USER = creds['username']
            rc, out = kcli('datasets', 'list', '-m', timeout=120)
            AUTO_OK = rc == 0
            if not AUTO_OK:
                print('AUTO-CONTINUE OFF: Kaggle API not reachable (is Internet on? are the credentials right?)\n', out[-400:])
STATE = {}
if AUTO_OK:
    STATE_TMP.mkdir(parents=True, exist_ok=True)
    for name, overwrite in ((DS_RESULTS, True), (DS_CACHE, False)):
        if ds_status(name) is None:
            print(f'  [state] {ds_id(name)} does not exist yet (first session)'); continue
        if name == DS_CACHE:
            want = json.load(open(STATE_FILE)).get('cache_files_uploaded', 0) if STATE_FILE.exists() else 1
            if n_cache_files() >= want:
                print('  [state] preprocessed cache already complete locally'); continue
        dl = STATE_TMP / f'dl_{name}'
        rc, out = kcli('datasets', 'download', ds_id(name), '-p', dl, '--unzip', '-o', '-q')
        if rc: rc, out = kcli('datasets', 'download', '-d', ds_id(name), '-p', dl, '--unzip', '-o', '-q')
        n = unpack_into(dl, DRIVE, overwrite) if rc == 0 else 0
        print(f'  [state] restored {n} files from {ds_id(name)}' + ('' if rc == 0 else ' - DOWNLOAD FAILED ' + out[-300:]))
        shutil.rmtree(dl, ignore_errors=True)
    if ds_status(DS_AUTH) is None:              # first run: keep the API key where API-started runs can read it
        auth = STATE_TMP / 'picai_auth.json'; json.dump(creds, open(auth, 'w'))
        ds_upload(DS_AUTH, [auth], 'PICAI benchmark auth')
    STATE = json.load(open(STATE_FILE)) if STATE_FILE.exists() else {}
    STATE['session'] = STATE.get('session', 0) + 1
    RESERVE_MIN = 45                             # extra time at the end for uploads + starting the next session
    print(f"AUTO-CONTINUE ON: session {STATE['session']} of max {MAX_SESSIONS} | run type: "
          f"{'Save & Run All' if IS_BATCH else 'interactive (will NOT start the next session itself)'}")
START_RUNS, START_ZIPS = n_runs_done(), n_zips_done()

def internet_ok():
    import socket
    try:
        socket.create_connection(('zenodo.org', 443), timeout=5).close(); return True
    except OSError:
        return False

if IN_KAGGLE:
    n_inputs = len({p for pat in ('input/*/picai_benchmark', 'input/*/*/picai_benchmark', 'input/*/*/*/picai_benchmark',
                                  'input/*/*/*/*/picai_benchmark') for p in KAGGLE_ROOT.glob(pat)})
    zips_done = [k for k in range(5) if (CACHE_DIR / f'_done_images_fold{k}').exists()]
    checks = [
        ('GPU (Settings -> Accelerator -> GPU T4 x2)', DEVICE == 'cuda',
         torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'NONE - training will be skipped'),
        ('Internet (Settings -> Internet -> On)', internet_ok(), ''),
        ('API secrets KAGGLE_USERNAME + KAGGLE_KEY (Add-ons -> Secrets, both ticked)', AUTO_OK or not AUTO_CONTINUE,
         'auto-continue ON' if AUTO_OK else 'auto-continue OFF - progress is only in this version\'s Output'),
        ('Previous outputs attached (Add Input -> Your Work -> Notebooks)', n_inputs > 0 or len(zips_done) > 0,
         f'{n_inputs} attached'),
    ]
    if not AUTO_CONTINUE:
        checks = [c for c in checks if not c[0].startswith('API secrets')]
    print('\n' + '=' * 78 + '\nSETUP CHECK')
    for label, ok, info in checks:
        print(f"  [{'OK' if ok else '!!'}] {label}  {info}")
    print(f'  image zips preprocessed so far: {zips_done or "none"}  ({5 - len(zips_done)} still to do, '
          f'~2-3 h each on Kaggle)')
    print(f'  training runs finished: {START_RUNS}/25')
    if DEVICE != 'cuda' and len(zips_done) == 5:
        print('  !! Preprocessing is complete and there is no GPU: this session can do NOTHING useful. Stop it and '
              'turn on GPU T4 x2.')
    print('=' * 78 + '\n')
print(f"finished runs available: {START_RUNS} | "
      f"preprocessed studies: {len([p for p in CACHE_DIR.glob('*.json') if not p.name.startswith('_')])}")

# %% [markdown]
# ## 2. Data
# ### 2a. (DEBUG only) synthetic dataset with the PI-CAI folder structure

# %%
def make_synthetic_picai(raw_dir, labels_dir, n_cases=40, seed=0):
    """Writes fake bpMRI studies in exactly the PI-CAI layout so every downstream step is exercised."""
    rng = np.random.default_rng(seed)
    gl_dir = labels_dir / 'anatomical_delineations/whole_gland/AI/Bosma22b'
    hum_dir = labels_dir / 'csPCa_lesion_delineations/human_expert/resampled'
    ai_dir = labels_dir / 'csPCa_lesion_delineations/AI/Bosma22a'
    for d in (gl_dir, hum_dir, ai_dir, labels_dir / 'clinical_information'):
        d.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n_cases):
        pid = 10000 + (i if i < n_cases - 3 else i - 3)          # last 3 studies = repeat patients
        sid = 1000000 + i
        pos = rng.random() < 0.3
        nx, ny, nz, sp = 128, 128, 14, (0.6, 0.6, 3.0)
        z, y, x = np.mgrid[0:nz, 0:ny, 0:nx].astype(np.float32)
        cz, cy, cx = nz / 2 + rng.normal(0, .5), ny / 2 + rng.normal(0, 4), nx / 2 + rng.normal(0, 4)
        gland = (((x - cx) * sp[0] / 22) ** 2 + ((y - cy) * sp[1] / 17) ** 2 + ((z - cz) * sp[2] / 15) ** 2) <= 1
        t2 = 200 + 40 * rng.standard_normal(gland.shape) + 150 * gland
        t2 *= 1 + 0.4 * x / nx                                    # bias field
        adc = 1400 + 100 * rng.standard_normal(gland.shape) - 200 * gland
        hbv = 20 + 5 * rng.standard_normal(gland.shape) + 10 * gland
        les = np.zeros_like(gland)
        if pos:
            lz, ly, lx = cz + rng.integers(-1, 2), cy + rng.normal(0, 5), cx + rng.normal(0, 6)
            les = (((x - lx) * sp[0]) ** 2 + ((y - ly) * sp[1]) ** 2 + ((z - lz) * sp[2]) ** 2) <= 6 ** 2
            les &= gland
            t2 -= 120 * les; adc -= 600 * les; hbv += 25 * les
        def to_img(a, spacing=sp, origin=(0., 0., 0.)):
            im = sitk.GetImageFromArray(a.astype(np.float32)); im.SetSpacing(spacing); im.SetOrigin(origin); return im
        cdir = raw_dir / str(pid); cdir.mkdir(parents=True, exist_ok=True)
        stem = f'{pid}_{sid}'
        sitk.WriteImage(to_img(t2), str(cdir / f'{stem}_t2w.mha'))
        shift = (rng.normal(0, 1), rng.normal(0, 1), 0.)            # DWI slightly misaligned, lower resolution
        for arr, nm in ((adc, 'adc'), (hbv, 'hbv')):
            im = sitk.Resample(to_img(arr), [64, 64, nz], sitk.Transform(), sitk.sitkLinear, shift, (1.2, 1.2, 3.0))
            sitk.WriteImage(im, str(cdir / f'{stem}_{nm}.mha'))
        msk = to_img(gland.astype(np.uint8)); sitk.WriteImage(sitk.Cast(msk, sitk.sitkUInt8), str(gl_dir / f'{stem}.nii.gz'))
        if pos and i % 4 != 3:   # one positive in four has no lesion mask -> exercises the fallback
            tgt = hum_dir if i % 2 == 0 else ai_dir
            sitk.WriteImage(sitk.Cast(to_img(les.astype(np.uint8)), sitk.sitkUInt8), str(tgt / f'{stem}.nii.gz'))
        rows.append(dict(patient_id=pid, study_id=sid, case_csPCa='YES' if pos else 'NO', case_ISUP=2 if pos else 0,
                         center='SYN'))
    pd.DataFrame(rows).to_csv(labels_dir / 'clinical_information/marksheet.csv', index=False)

if DEBUG and not (LABELS_DIR / 'clinical_information/marksheet.csv').exists():
    make_synthetic_picai(RAW_DIR, LABELS_DIR, N_DEBUG_CASES)
    print('synthetic dataset written')

# %% [markdown]
# ### 2b. Labels (`picai_labels`)

# %%
if not DEBUG and not (LABELS_DIR / 'clinical_information/marksheet.csv').exists():
    subprocess.run(['git', 'clone', '--depth', '1', LABELS_GIT, str(LABELS_DIR)], check=True)

marks = pd.read_csv(LABELS_DIR / 'clinical_information/marksheet.csv')
marks['case_id'] = marks['patient_id'].astype(str) + '_' + marks['study_id'].astype(str)
if 'case_csPCa' in marks:
    marks['label'] = (marks['case_csPCa'].astype(str).str.upper() == 'YES').astype(int)
else:
    marks['label'] = (marks['case_ISUP'] >= 2).astype(int)

def index_masks(sub):
    return {Path(p).name.replace('.nii.gz', ''): p for p in glob.glob(str(LABELS_DIR / sub / '**/*.nii.gz'), recursive=True)}

GLAND_MASKS = index_masks('anatomical_delineations/whole_gland')
LESION_HUMAN = index_masks('csPCa_lesion_delineations/human_expert/resampled')
LESION_AI = index_masks('csPCa_lesion_delineations/AI')
print(f"marksheet: {len(marks)} studies, {marks.patient_id.nunique()} patients, "
      f"csPCa+ {marks.label.sum()} ({marks.label.mean():.1%})")
print(f"gland masks {len(GLAND_MASKS)} | lesion masks human {len(LESION_HUMAN)}, AI {len(LESION_AI)}")
assert len(GLAND_MASKS) > 0, 'no gland masks found - check the picai_labels folder layout'

# %% [markdown]
# ### 2c. Preprocessing (one study → `(S, 3, 224, 224)` float16 slices + slice labels)

# %%
def n4_correct(img):
    img = sitk.Cast(img, sitk.sitkFloat32)
    small = sitk.Shrink(img, [4, 4, 1])
    mask = sitk.OtsuThreshold(small, 0, 1, 200)
    corr = sitk.N4BiasFieldCorrectionImageFilter()
    corr.SetMaximumNumberOfIterations([50, 50, 30])
    corr.Execute(small, mask)
    log_bias = corr.GetLogBiasFieldAsImage(img)
    return sitk.Cast(img / sitk.Exp(log_bias), sitk.sitkFloat32)

def rigid_register(fixed, moving, fixed_mask=None, max_shift_mm=10.0, max_rot_deg=10.0):
    """Rigid moving->fixed. Falls back to identity if the optimiser runs away (implausible motion)."""
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(32)
    reg.SetMetricSamplingStrategy(reg.RANDOM); reg.SetMetricSamplingPercentage(0.2, 0)
    if fixed_mask is not None:
        reg.SetMetricFixedMask(fixed_mask)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-3, numberOfIterations=100)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([2, 1]); reg.SetSmoothingSigmasPerLevel([1, 0])
    init = sitk.Euler3DTransform()
    init.SetCenter(fixed.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in fixed.GetSize()]))
    reg.SetInitialTransform(init, inPlace=False)
    try:
        tx = reg.Execute(fixed, moving)
        e = tx
        while not isinstance(e, sitk.Euler3DTransform):
            e = sitk.CompositeTransform(e).GetNthTransform(0) if e.GetName() == 'CompositeTransform' else sitk.Euler3DTransform(e)
        rot = np.degrees(np.abs(e.GetParameters()[:3])).max(); shift = np.linalg.norm(e.GetParameters()[3:])
        if rot > max_rot_deg or shift > max_shift_mm:
            return sitk.Euler3DTransform(), 'rejected'
        return e, 'ok'
    except RuntimeError:
        return sitk.Euler3DTransform(), 'failed'

def preprocess_case(case_id, img_paths, label, gland_path, lesion_path, out_dir):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1); torch.set_num_threads(1)
    flags = []
    t2 = sitk.ReadImage(img_paths['t2w'], sitk.sitkFloat32)
    adc = sitk.ReadImage(img_paths['adc'], sitk.sitkFloat32)
    hbv = sitk.ReadImage(img_paths['hbv'], sitk.sitkFloat32)
    if DO_N4:
        t2 = n4_correct(t2)
    # target grid: 0.5 mm in-plane, T2w slice thickness, T2w orientation/origin
    sp, sz = t2.GetSpacing(), t2.GetSize()
    new_sp = (INPLANE_SPACING, INPLANE_SPACING, sp[2])
    new_sz = [int(round(sz[i] * sp[i] / new_sp[i])) for i in range(3)]
    ref = sitk.Image(new_sz, sitk.sitkFloat32)
    ref.SetSpacing(new_sp); ref.SetOrigin(t2.GetOrigin()); ref.SetDirection(t2.GetDirection())
    def rs(img, interp=sitk.sitkLinear, tx=None):
        return sitk.Resample(img, ref, tx or sitk.Transform(), interp, 0.0, img.GetPixelID())

    gland_img = None
    if gland_path is not None:
        gland_img = sitk.Cast(sitk.ReadImage(gland_path) > 0, sitk.sitkUInt8)
        gland_img = sitk.Resample(gland_img, t2, sitk.Transform(), sitk.sitkNearestNeighbor, 0)   # T2w grid
        if sitk.GetArrayViewFromImage(gland_img).sum() == 0:
            gland_img = None
    if gland_img is None:
        flags.append('no_gland_mask')

    tx = None
    if DO_REGISTRATION:
        fmask = sitk.BinaryDilate(gland_img, [20, 20, 2]) if gland_img is not None else None
        tx, status = rigid_register(t2, hbv, fmask)
        if status != 'ok':
            flags.append(f'registration_{status}')
    T2, ADC, HBV = (sitk.GetArrayFromImage(rs(t2)), sitk.GetArrayFromImage(rs(adc, tx=tx)),
                    sitk.GetArrayFromImage(rs(hbv, tx=tx)))
    nz, ny, nx = T2.shape
    if gland_img is not None:
        G = sitk.GetArrayFromImage(rs(gland_img, sitk.sitkNearestNeighbor)) > 0
    else:   # fallback: central 80 mm box over the central 60% of slices
        G = np.zeros_like(T2, bool); h = int(40 / INPLANE_SPACING)
        G[int(.2 * nz):int(.8 * nz) + 1, ny // 2 - h:ny // 2 + h, nx // 2 - h:nx // 2 + h] = True
    L = None
    if lesion_path is not None:
        L = sitk.Cast(sitk.ReadImage(lesion_path) > 0, sitk.sitkUInt8)
        L = sitk.GetArrayFromImage(sitk.Resample(L, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0)) > 0

    # z-score within the gland, per channel, per patient
    vol = np.stack([T2, ADC, HBV]).astype(np.float32)
    for c in range(3):
        v = vol[c][G]
        vol[c] = (vol[c] - v.mean()) / (v.std() + 1e-6)
    vol = np.clip(vol, -5, 5)

    # square in-plane crop around the gland (+ margin), all slices
    zz, yy, xx = np.where(G)
    m = int(round(CROP_MARGIN_MM / INPLANE_SPACING))
    cy, cx = (yy.min() + yy.max()) / 2, (xx.min() + xx.max()) / 2
    side = int(max(yy.max() - yy.min(), xx.max() - xx.min()) + 2 * m)
    y0, x0 = int(round(cy - side / 2)), int(round(cx - side / 2))
    pad = side
    volp = np.pad(vol, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    crop = volp[:, :, y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]          # (3, z, s, s)
    Gc = np.pad(G, ((0, 0), (pad, pad), (pad, pad)))[:, y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]

    area = Gc.sum((1, 2))
    keep = area >= MIN_GLAND_FRAC * area.max()
    les_slice = np.zeros(nz, bool)
    if L is not None:
        Lc = np.pad(L, ((0, 0), (pad, pad), (pad, pad)))[:, y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]
        les_slice = Lc.sum((1, 2)) >= LESION_MIN_PIX
        keep |= les_slice
    idx = np.where(keep)[0]

    if label == 1 and les_slice[idx].sum() > 0:
        y_slice = les_slice[idx].astype(np.uint8)
    elif label == 1:
        y_slice = np.ones(len(idx), np.uint8)        # positive study without usable lesion mask
        flags.append('pos_without_lesion_mask')
    else:
        y_slice = np.zeros(len(idx), np.uint8)

    x = torch.from_numpy(crop[:, idx].transpose(1, 0, 2, 3).copy())                # (S, 3, s, s)
    x = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode='bilinear', align_corners=False, antialias=True)
    np.savez_compressed(out_dir / f'{case_id}.npz', x=x.numpy().astype(np.float16), y=y_slice, z=idx)
    meta = dict(case_id=case_id, label=int(label), n_slices=int(len(idx)), n_lesion_slices=int(y_slice.sum() if label else 0),
                crop_mm=float(side * INPLANE_SPACING), flags=flags)
    json.dump(meta, open(out_dir / f'{case_id}.json', 'w'))
    return meta

def find_cases(root):
    out = {}
    for p in glob.glob(str(root / '**/*_t2w.mha'), recursive=True):
        cid = Path(p).name[:-len('_t2w.mha')]
        d = Path(p).parent
        paths = {s: str(d / f'{cid}_{s}.mha') for s in ('t2w', 'adc', 'hbv')}
        if all(Path(v).exists() for v in paths.values()):
            out[cid] = paths
    return out

def preprocess_all(cases):
    lab = marks.set_index('case_id')['label']
    todo = [c for c in cases if c in lab.index and not (CACHE_DIR / f'{c}.json').exists()]
    print(f'{len(cases)} studies found, {len(todo)} to preprocess')
    t0, done, errors = time.time(), 0, []
    args = [(c, cases[c], int(lab[c]), GLAND_MASKS.get(c), LESION_HUMAN.get(c) or LESION_AI.get(c), CACHE_DIR) for c in todo]
    if N_PREP_WORKERS > 1 and len(todo) > 1:
        with ProcessPoolExecutor(N_PREP_WORKERS) as ex:
            futs = {ex.submit(preprocess_case, *a): a[0] for a in args}
            for f in as_completed(futs):                     # (one zip ~ 300 studies; minutes, not hours)
                try: f.result()
                except Exception as e: errors.append((futs[f], repr(e)))
                done += 1
                if done % 50 == 0: print(f'  {done}/{len(todo)}  {(time.time()-t0)/done:.1f}s/case')
    else:
        for a in args:
            try: preprocess_case(*a)
            except Exception as e: errors.append((a[0], repr(e)))
    for c, e in errors: print('ERROR', c, e)
    return errors

# %% [markdown]
# ### 2d. Download → preprocess, one Zenodo zip at a time (keeps local disk usage low; resumable)

# %%
if DEBUG:
    preprocess_all(find_cases(RAW_DIR))
else:
    for k in range(5):
        marker = CACHE_DIR / f'_done_images_fold{k}'
        if marker.exists():
            print(f'images fold {k}: already preprocessed'); continue
        # time one zip took before (measured, persisted with the cache); first zip assumed to take up to 3 h
        prep_log = CACHE_DIR / '_prep_minutes.json'
        prev = json.load(open(prep_log)) if prep_log.exists() else {}
        need = 1.25 * max(prev.values(), default=180) + RESERVE_MIN
        if minutes_left() < need:
            print(f'not enough session time left for image zip {k} ({minutes_left():.0f} min left, ~{need:.0f} needed)'
                  ' - continue in the next session'); break
        t_zip = time.time()
        zpath = WORK / f'picai_public_images_fold{k}.zip'
        print(f'downloading images fold {k} ...')
        subprocess.run(['wget', '-q', '-c', '-O', str(zpath), ZENODO_URL.format(k)], check=True)
        shutil.rmtree(RAW_DIR, ignore_errors=True); RAW_DIR.mkdir()
        with zipfile.ZipFile(zpath) as zf: zf.extractall(RAW_DIR)
        zpath.unlink()
        errs = preprocess_all(find_cases(RAW_DIR))
        shutil.rmtree(RAW_DIR, ignore_errors=True); RAW_DIR.mkdir()
        json.dump(errs, open(CACHE_DIR / f'_errors_images_fold{k}.json', 'w'))
        prev[str(k)] = (time.time() - t_zip) / 60; json.dump(prev, open(prep_log, 'w'))
        marker.touch()

DATA_READY = DEBUG or all((CACHE_DIR / f'_done_images_fold{k}').exists() for k in range(5))
if AUTO_OK:
    save_cache_state()        # upload new preprocessing right away (a crash later in this session can't lose it)
if not DATA_READY:
    print('PREPROCESSING NOT FINISHED in this session - folds/training are skipped; run the notebook again.')

# %% [markdown]
# ### 2e. Dataset summary + all slices into one memory-mapped array on local disk

# %%
if DATA_READY:
    case_files = sorted(p for p in CACHE_DIR.glob('*.json') if not p.name.startswith('_'))   # skip _errors_* logs
    meta = pd.DataFrame([json.load(open(p)) for p in case_files])
    prep_errors = [e for p in CACHE_DIR.glob('_errors_images_fold*.json') for e in json.load(open(p))]
    if prep_errors:
        print(f'{len(prep_errors)} studies failed preprocessing and are excluded:', [e[0] for e in prep_errors][:20])
    meta = meta.merge(marks[['case_id', 'patient_id']], on='case_id', how='left').sort_values('case_id').reset_index(drop=True)
    flag_counts = pd.Series([f for fl in meta['flags'] for f in fl]).value_counts()
    summary = pd.DataFrame({
        'studies': [len(meta)], 'patients': [meta.patient_id.nunique()], 'csPCa+ studies': [meta.label.sum()],
        'csPCa+ %': [round(100 * meta.label.mean(), 1)], 'slices': [meta.n_slices.sum()],
        'lesion-positive slices': [meta.n_lesion_slices.sum()], 'median slices/study': [meta.n_slices.median()],
        'median crop (mm)': [round(meta.crop_mm.median(), 1)],
        **{f'flag: {k}': [v] for k, v in flag_counts.items()}}).T.rename(columns={0: 'value'})
    summary.to_csv(RESULTS_DIR / 'tables/dataset_summary.csv')
    print(summary.to_string())

    MM_PATH = WORK / 'slices.npy'
    offsets = np.concatenate([[0], np.cumsum(meta.n_slices.values)])
    N_SLICES = int(offsets[-1])
    meta['row0'], meta['row1'] = offsets[:-1], offsets[1:]
    need_build = not MM_PATH.exists() or np.load(MM_PATH, mmap_mode='r').shape[0] != N_SLICES
    SLICE_Y = np.zeros(N_SLICES, np.int64)
    mm = np.lib.format.open_memmap(MM_PATH, mode='w+' if need_build else 'r', dtype=np.float16,
                                   shape=(N_SLICES, 3, IMG_SIZE, IMG_SIZE) if need_build else None)
    t0 = time.time()
    for r in meta.itertuples():
        d = np.load(CACHE_DIR / f'{r.case_id}.npz')
        SLICE_Y[r.row0:r.row1] = d['y']
        if need_build: mm[r.row0:r.row1] = d['x']
    if need_build: mm.flush()
    del mm
    print(f'{N_SLICES} slices in {MM_PATH} ({time.time()-t0:.0f}s)')

# %% [markdown]
# ## 3. Fixed patient-level stratified folds (shared by all five backbones)

# %%
if DATA_READY:
    FOLDS_CSV = RESULTS_DIR / 'folds.csv'
    if FOLDS_CSV.exists():
        folds = pd.read_csv(FOLDS_CSV)
        assert set(folds.case_id) == set(meta.case_id), 'cached folds do not match the dataset - delete folds.csv'
    else:
        sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        meta['fold'] = -1
        for f, (_, te) in enumerate(sgkf.split(meta, meta.label, meta.patient_id)):
            meta.loc[te, 'fold'] = f
        meta['inner_val'] = 0           # per outer fold: which training studies form the inner-validation split
        folds = meta[['case_id', 'patient_id', 'label', 'fold']].copy()
        for f in range(N_FOLDS):
            tr = folds[folds.fold != f]
            inner = StratifiedGroupKFold(n_splits=max(2, round(1 / INNER_VAL_FRAC)), shuffle=True, random_state=SEED + f)
            _, iv = next(inner.split(tr, tr.label, tr.patient_id))
            folds[f'innerval_f{f}'] = 0
            folds.loc[tr.index[iv], f'innerval_f{f}'] = 1
        folds.to_csv(FOLDS_CSV, index=False)
    meta = meta.drop(columns=[c for c in ('fold', 'inner_val') if c in meta]).merge(folds, on=['case_id', 'patient_id', 'label'])
    assert meta.groupby('patient_id').fold.nunique().max() == 1, 'patient leakage across folds'
    print(pd.crosstab(meta.fold, meta.label, margins=True))

# %% [markdown]
# ## 4. Models

# %%
class CrossAttnBlock(nn.Module):
    def __init__(self, dim, heads, drop):
        super().__init__()
        self.nq, self.nkv, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * dim, dim))
    def forward(self, q, kv):
        kv = self.nkv(kv)
        q = q + self.attn(self.nq(q), kv, kv, need_weights=False)[0]
        return q + self.mlp(self.n2(q))

class HybridCNNTransformer(nn.Module):
    """ResNet-18 branch (local texture, 7x7 tokens) + DeiT-Tiny branch (global context, 196+1 tokens),
    fused by bidirectional cross-attention; both branches ImageNet-pretrained."""
    def __init__(self, pretrained=True, dim=192, heads=3, fusion_dropout=0.1, num_classes=2):
        super().__init__()
        self.cnn = timm.create_model('resnet18.tv_in1k', pretrained=pretrained, features_only=True, out_indices=(4,))
        self.vit = timm.create_model('deit_tiny_patch16_224.fb_in1k', pretrained=pretrained, num_classes=0)
        c = self.cnn.feature_info.channels()[-1]
        self.proj = nn.Sequential(nn.Linear(c, dim), nn.LayerNorm(dim))
        self.pos = nn.Parameter(torch.zeros(1, (IMG_SIZE // 32) ** 2, dim)); nn.init.trunc_normal_(self.pos, std=.02)
        self.cnn_from_vit = CrossAttnBlock(dim, heads, fusion_dropout)
        self.vit_from_cnn = CrossAttnBlock(dim, heads, fusion_dropout)
        self.head = nn.Sequential(nn.LayerNorm(2 * dim), nn.Dropout(fusion_dropout), nn.Linear(2 * dim, num_classes))
    def forward(self, x):
        c = self.proj(self.cnn(x)[-1].flatten(2).transpose(1, 2)) + self.pos
        t = self.vit.forward_features(x)
        c2, t2 = self.cnn_from_vit(c, t), self.vit_from_cnn(t, c)
        return self.head(torch.cat([c2.mean(1), t2[:, 0]], 1))
    def new_parameters(self):   # randomly initialised parts -> 'head' learning rate
        for m in (self.proj, self.cnn_from_vit, self.vit_from_cnn, self.head):
            yield from m.parameters()
        yield self.pos

def build_model(name, cfg=None):
    cfg = cfg or MODELS[name]
    if cfg['timm'] is None:
        return HybridCNNTransformer(PRETRAINED, fusion_dropout=cfg.get('fusion_dropout', 0.1))
    return timm.create_model(cfg['timm'], pretrained=PRETRAINED, num_classes=2)

def split_params(model):
    head = list(model.new_parameters()) if hasattr(model, 'new_parameters') else list(model.get_classifier().parameters())
    ids = {id(p) for p in head}
    return [p for p in model.parameters() if id(p) not in ids], head

N_PARAMS = {}
for n in MODELS:
    m = build_model(n); N_PARAMS[n] = sum(p.numel() for p in m.parameters()) / 1e6
    with torch.no_grad(): assert m(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)).shape == (1, 2)
    del m
print({k: round(v, 2) for k, v in N_PARAMS.items()}, '(M params)')

# %% [markdown]
# ## 5. Training & inference

# %%
class SliceDS(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows, self.mm = np.asarray(rows), None
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        if self.mm is None: self.mm = np.load(MM_PATH, mmap_mode='r')   # opened lazily, once per worker
        r = self.rows[i]
        return torch.from_numpy(np.asarray(self.mm[r], dtype=np.float32)), SLICE_Y[r]

def gpu_augment(x, rot_deg=10.0, elastic_alpha=0.03, elastic_p=0.5, jitter=0.1):
    """Random horizontal flip, rotation ±10°, elastic deformation, per-channel intensity jitter (on the GPU)."""
    B, C, H, W = x.shape; dev = x.device
    flip = torch.rand(B, device=dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    a = (torch.rand(B, device=dev) * 2 - 1) * math.radians(rot_deg)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = a.cos(), -a.sin(), a.sin(), a.cos()
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    disp = (torch.rand(B, 2, 6, 6, device=dev) * 2 - 1) * elastic_alpha
    disp = F.interpolate(disp, size=(H, W), mode='bicubic', align_corners=False).permute(0, 2, 3, 1)
    disp = disp * (torch.rand(B, 1, 1, 1, device=dev) < elastic_p)
    x = F.grid_sample(x, grid + disp, mode='bilinear', padding_mode='zeros', align_corners=False)
    scale = 1 + jitter * torch.randn(B, C, 1, 1, device=dev)
    shift = jitter * torch.randn(B, C, 1, 1, device=dev)
    return x * scale + shift

def case_rows(df):
    return np.concatenate([np.arange(a, b) for a, b in zip(df.row0, df.row1)])

@torch.no_grad()
def predict_cases(model, df):
    """Per-study score = mean of the top-k slice csPCa probabilities."""
    model.eval()
    rows = case_rows(df)
    dl = torch.utils.data.DataLoader(SliceDS(rows), batch_size=BATCH_SIZE * 2, shuffle=False,
                                     num_workers=NUM_WORKERS, pin_memory=DEVICE == 'cuda')
    probs = []
    for x, _ in dl:
        with torch.autocast('cuda', dtype=torch.float16, enabled=DEVICE == 'cuda'):
            probs.append(model(x.to(DEVICE, non_blocking=True)).float().softmax(1)[:, 1].cpu())
    probs = torch.cat(probs).numpy()
    out, i = [], 0
    for n in (df.row1 - df.row0).values:
        p = np.sort(probs[i:i + n])[::-1]; out.append(float(p[:min(TOPK, n)].mean())); i += n
    return np.array(out)

def youden_threshold(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    thr = np.minimum(thr, 1.0)                       # roc_curve's first threshold is +inf
    return float(thr[np.argmax(tpr - fpr)])

def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float('nan')

def train_one(name, fold, cfg=None, tag=None):
    cfg = cfg or MODELS[name]
    tag = tag or slug(name)
    out_path = RESULTS_DIR / 'runs' / f'{tag}_fold{fold}.json'
    if out_path.exists():
        return json.load(open(out_path))
    seed_everything(SEED + fold)
    tr_all = meta[meta.fold != fold]
    iv = tr_all[tr_all[f'innerval_f{fold}'] == 1]
    tr = tr_all[tr_all[f'innerval_f{fold}'] == 0]
    te = meta[meta.fold == fold]
    rows = case_rows(tr)
    y_tr = SLICE_Y[rows]
    counts = np.bincount(y_tr, minlength=2)
    class_w = torch.tensor(len(y_tr) / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=DEVICE)
    dl = torch.utils.data.DataLoader(SliceDS(rows), batch_size=BATCH_SIZE, shuffle=True, drop_last=True,
                                     num_workers=NUM_WORKERS, pin_memory=DEVICE == 'cuda',
                                     persistent_workers=NUM_WORKERS > 0)
    steps = len(dl) if MAX_STEPS_PER_EPOCH is None else min(len(dl), MAX_STEPS_PER_EPOCH)

    model = build_model(name, cfg).to(DEVICE)
    bb, head = split_params(model)
    crit = nn.CrossEntropyLoss(weight=class_w)
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE == 'cuda')
    hist = []

    def run_epoch(opt, sched, params):
        model.train(); tot, n = 0.0, 0
        for i, (x, y) in enumerate(dl):
            if i >= steps: break
            x, y = gpu_augment(x.to(DEVICE, non_blocking=True)), y.to(DEVICE)
            with torch.autocast('cuda', dtype=torch.float16, enabled=DEVICE == 'cuda'):
                loss = crit(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            scaler.step(opt); scaler.update()
            if sched: sched.step()
            tot += loss.item() * len(y); n += len(y)
        return tot / max(n, 1)

    t0 = time.time()
    # stage 1: head-only warm-up (backbone frozen)
    for p in bb: p.requires_grad_(False)
    opt = torch.optim.AdamW(head, lr=cfg['lr_head'], weight_decay=WEIGHT_DECAY)
    for e in range(WARMUP_EPOCHS):
        l = run_epoch(opt, None, head)
        auc = safe_auc(iv.label.values, predict_cases(model, iv))
        hist.append(dict(stage='warmup', epoch=e, loss=l, val_auc=auc))
        print(f'  [{name} f{fold}] warmup {e}  loss {l:.4f}  innerval AUROC {auc:.4f}')
    # stage 2: end-to-end, discriminative LRs, cosine annealing
    for p in bb: p.requires_grad_(True)
    opt = torch.optim.AdamW([{'params': bb, 'lr': cfg['lr_bb']}, {'params': head, 'lr': cfg['lr_head']}],
                            weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS * steps)
    best, best_state, bad = -1.0, None, 0
    for e in range(MAX_EPOCHS):
        if minutes_left() < RESERVE_MIN / 2:
            raise OutOfTime()
        l = run_epoch(opt, sched, bb + head)
        auc = safe_auc(iv.label.values, predict_cases(model, iv))
        hist.append(dict(stage='finetune', epoch=e, loss=l, val_auc=auc))
        print(f'  [{name} f{fold}] epoch {e}  loss {l:.4f}  innerval AUROC {auc:.4f}  ({time.time()-t0:.0f}s)')
        if np.nan_to_num(auc, nan=0) > best + 1e-4 or best_state is None:
            best, bad = np.nan_to_num(auc, nan=0), 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE: break
    model.load_state_dict(best_state)
    s_iv = predict_cases(model, iv)
    thr = youden_threshold(iv.label.values, s_iv) if iv.label.nunique() == 2 else 0.5
    s_te = predict_cases(model, te)
    res = dict(model=name, tag=tag, fold=fold, cfg=cfg, n_params_m=N_PARAMS.get(name),
               threshold=thr, innerval_auc=safe_auc(iv.label.values, s_iv),
               test_cases=te.case_id.tolist(), test_y=te.label.astype(int).tolist(), test_scores=s_te.tolist(),
               history=hist, train_seconds=time.time() - t0, n_train_slices=int(len(rows)),
               slice_class_counts=counts.tolist())
    if name in SAVE_CHECKPOINTS and tag == slug(name):
        (RESULTS_DIR / 'checkpoints').mkdir(exist_ok=True)
        torch.save({k: v.half() for k, v in best_state.items()}, RESULTS_DIR / 'checkpoints' / f'{tag}_fold{fold}.pt')
    json.dump(res, open(out_path, 'w'))
    print(f'  [{name} f{fold}] done: test AUROC {safe_auc(te.label.values, s_te):.4f}  thr {thr:.3f}')
    del model, opt; torch.cuda.empty_cache() if DEVICE == 'cuda' else None
    return res

# %% [markdown]
# ## 6. Run all 5 backbones × 5 folds
# Resumable: finished (model, fold) runs are skipped. Rough T4 times per fold: ResNet-50 / EfficientNet-B3 /
# Swin-T / Hybrid ≈ 15–30 min, ViT-B/16 ≈ 40–60 min. Expect to need several Colab sessions for all 25 runs.

# %%
# conservative per-fold minutes on a T4, replaced by measured times once a model has finished a fold
EST_MIN = {'ResNet-50': 30, 'EfficientNet-B3': 35, 'ViT-B/16': 75, 'Swin-T': 40, 'Hybrid CNN–Transformer': 30}

def estimated_minutes(name):
    done = [json.load(open(p))['train_seconds'] / 60 for p in (RESULTS_DIR / 'runs').glob(f'{slug(name)}_fold*.json')]
    return 1.15 * max(done) if done else EST_MIN.get(name, 60)

def run_all():
    if not DATA_READY:
        return
    if DEVICE == 'cpu' and not DEBUG:
        print('NO GPU: training skipped. Preprocessing is done, so this output can be attached to a GPU session.\n'
              'Kaggle: Settings -> Accelerator -> GPU T4 x2.')
        return
    for name in MODELS:
        for fold in range(N_FOLDS):
            if (RESULTS_DIR / 'runs' / f'{slug(name)}_fold{fold}.json').exists():
                continue
            need = estimated_minutes(name) + RESERVE_MIN
            if minutes_left() < need:
                print(f'STOPPING: {minutes_left():.0f} min left in this session, next run ({name} fold {fold}) '
                      f'needs ~{need:.0f}. Run the notebook again to continue.')
                return
            print(f'=== {name} | fold {fold} ===  ({minutes_left():.0f} min left in session)')
            try:
                train_one(name, fold)
                save_results_state()          # auto-continue: progress saved after every finished run
            except OutOfTime:
                print(f'STOPPING mid-run ({name} fold {fold}, not saved): session time budget reached.'); return

run_all()
n_done = len([p for p in (RESULTS_DIR / 'runs').glob('*.json') if not p.name.startswith(('sweep', 'Hybrid_tuned'))])
print(f'{n_done}/{len(MODELS) * N_FOLDS} runs finished' +
      ('  -> ALL 25 RUNS COMPLETE' if n_done == len(MODELS) * N_FOLDS else '  -> run the notebook again to continue'))

# %% [markdown]
# ## 7. Evaluation
# All binary metrics come straight from the confusion matrix at each model's own fold-specific Youden threshold
# (chosen on the inner-validation split). **Table 1** = mean ± SD over the 5 test folds.
# Pooled out-of-fold predictions (all 1,500 studies) give the bootstrap 95% CIs and the significance tests.

# %%
runs_all = sorted((RESULTS_DIR / 'runs').glob('*.json'))
finished = {n: sum((RESULTS_DIR / 'runs' / f'{slug(n)}_fold{f}.json').exists() for f in range(N_FOLDS)) for n in MODELS}
EVAL_READY = DATA_READY and any(v == N_FOLDS for v in finished.values())
print('folds finished per model:', finished, '| evaluating' if EVAL_READY else '| nothing to evaluate yet')

# %%
if EVAL_READY:
    def binary_metrics(y, s, thr=None, p=None):
        """s = scores (for AUROC); binary predictions p = (s >= thr), or pass p directly."""
        y = np.asarray(y).astype(int); s = np.asarray(s)
        p = (s >= thr).astype(int) if p is None else np.asarray(p).astype(int)
        tp = int(((p == 1) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
        fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
        sens = tp / (tp + fn) if tp + fn else float('nan')
        spec = tn / (tn + fp) if tn + fp else float('nan')
        prec = tp / (tp + fp) if tp + fp else 0.0
        return dict(Accuracy=(tp + tn) / len(y), Precision=prec, Sensitivity=sens, Specificity=spec,
                    F1=2 * prec * sens / (prec + sens) if prec + sens else 0.0,
                    F1_weighted=f1_score(y, p, average='weighted'), AUROC=safe_auc(y, s),
                    MCC=matthews_corrcoef(y, p), Kappa=cohen_kappa_score(y, p), TP=tp, TN=tn, FP=fp, FN=fn)

    METRICS = ['Accuracy', 'Precision', 'Sensitivity', 'Specificity', 'F1', 'F1_weighted', 'AUROC', 'MCC', 'Kappa']

    def load_runs(tag_filter=None):
        runs = [json.load(open(p)) for p in sorted((RESULTS_DIR / 'runs').glob('*.json'))]
        return [r for r in runs if tag_filter is None or tag_filter(r['tag'])]

    runs = load_runs(lambda t: t in {slug(n) for n in MODELS})
    per_fold = pd.DataFrame([dict(Model=r['model'], Fold=r['fold'], Threshold=r['threshold'],
                                  **binary_metrics(r['test_y'], r['test_scores'], r['threshold'])) for r in runs])
    complete = [n for n in MODELS if (per_fold.Model == n).sum() == N_FOLDS]
    print('models with all folds finished:', complete)
    per_fold.to_csv(RESULTS_DIR / 'tables/per_fold_metrics.csv', index=False)

    # pooled out-of-fold predictions: one row per study, one column per model; binary prediction uses fold threshold
    oof_s, oof_p = {}, {}
    for n in complete:
        rr = [r for r in runs if r['model'] == n]
        oof_s[n] = pd.Series({c: s for r in rr for c, s in zip(r['test_cases'], r['test_scores'])})
        oof_p[n] = pd.Series({c: int(s >= r['threshold']) for r in rr for c, s in zip(r['test_cases'], r['test_scores'])})
    OOF = pd.DataFrame(oof_s).join(meta.set_index('case_id')[['label', 'fold']])
    OOF_PRED = pd.DataFrame(oof_p).loc[OOF.index]
    OOF.to_csv(RESULTS_DIR / 'tables/oof_scores.csv')

    def bootstrap_ci(y, s, p, n_boot=2000, seed=SEED):
        rng = np.random.default_rng(seed); y, s, p = map(np.asarray, (y, s, p)); aucs, mccs = [], []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            if len(np.unique(y[i])) < 2: continue
            aucs.append(roc_auc_score(y[i], s[i])); mccs.append(matthews_corrcoef(y[i], p[i]))
        return np.percentile(aucs, [2.5, 97.5]), np.percentile(mccs, [2.5, 97.5])

    table1, pooled = [], []
    for n in complete:
        d = per_fold[per_fold.Model == n]
        table1.append(dict(Model=n, Family=MODELS[n]['family'],
                           **{m: f'{d[m].mean():.3f} ± {d[m].std(ddof=1):.3f}' for m in METRICS},
                           **{f'{m}_mean': d[m].mean() for m in METRICS}, **{f'{m}_sd': d[m].std(ddof=1) for m in METRICS},
                           Params_M=round(N_PARAMS[n], 2)))
        y = OOF.label.values; s = OOF[n].values; p = OOF_PRED[n].values
        pm = binary_metrics(y, s, p=p)          # p already thresholded with each fold's own Youden cut-off
        (alo, ahi), (mlo, mhi) = bootstrap_ci(y, s, p)
        pooled.append(dict(Model=n, **{m: pm[m] for m in METRICS}, AUROC_CI=f'{alo:.3f}–{ahi:.3f}',
                           MCC_CI=f'{mlo:.3f}–{mhi:.3f}', AUROC_lo=alo, AUROC_hi=ahi, TP=pm['TP'], TN=pm['TN'],
                           FP=pm['FP'], FN=pm['FN'],
                           Macro_recall=recall_score(y, p, average='macro')))
    table1 = pd.DataFrame(table1).sort_values('AUROC_mean', ascending=False).reset_index(drop=True)
    pooled = pd.DataFrame(pooled).set_index('Model').loc[table1.Model].reset_index()
    ORDER = list(table1.Model)
    show_cols = ['Model', 'Family'] + METRICS + ['Params_M']
    table1[show_cols].to_csv(RESULTS_DIR / 'tables/table1_mean_sd.csv', index=False)
    table1.to_csv(RESULTS_DIR / 'tables/table1_numeric.csv', index=False)
    pooled.to_csv(RESULTS_DIR / 'tables/table_pooled_oof.csv', index=False)
    try: open(RESULTS_DIR / 'tables/table1_mean_sd.md', 'w').write(table1[show_cols].to_markdown(index=False))
    except ImportError: pass
    print(table1[show_cols].to_string(index=False))
    print()
    print(pooled[['Model', 'AUROC', 'AUROC_CI', 'MCC', 'MCC_CI', 'Sensitivity', 'Specificity', 'Macro_recall']].round(4).to_string(index=False))

# %% [markdown]
# **Sensitivity/specificity check.** With both metrics computed from the confusion matrix they differ, as they should.
# The `Macro_recall` column is (sensitivity + specificity)/2 — a single number that, if mistakenly reported as both
# sensitivity and specificity, produces the identical-columns artefact seen in the earlier draft of Table 1.

# %% [markdown]
# ## 8. Statistical tests: DeLong (all pairs, Holm-corrected) and McNemar (top two)

# %%
if EVAL_READY:
    def _midrank(x):
        order = np.argsort(x); z = x[order]; n = len(x); t = np.zeros(n); i = 0
        while i < n:
            j = i
            while j < n and z[j] == z[i]: j += 1
            t[i:j] = 0.5 * (i + j - 1) + 1; i = j
        out = np.empty(n); out[order] = t; return out

    def delong_test(y, s1, s2):
        """Fast DeLong (Sun & Xu 2014) for two correlated ROC curves. Returns (auc1, auc2, z, p)."""
        y = np.asarray(y).astype(bool); preds = np.vstack([s1, s2]).astype(float)
        m, n = y.sum(), (~y).sum(); X, Y = preds[:, y], preds[:, ~y]
        tx = np.array([_midrank(r) for r in X]); ty = np.array([_midrank(r) for r in Y])
        tz = np.array([_midrank(np.concatenate([X[k], Y[k]])) for k in range(2)])
        aucs = tz[:, :m].sum(1) / m / n - (m + 1) / (2 * n)
        v01 = (tz[:, :m] - tx) / n; v10 = 1 - (tz[:, m:] - ty) / m
        S = np.cov(v01) / m + np.cov(v10) / n
        var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
        z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
        return aucs[0], aucs[1], z, 2 * norm.sf(abs(z))

    def holm(pvals):
        p = np.asarray(pvals); order = np.argsort(p); adj = np.empty_like(p); run = 0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (len(p) - rank) * p[i])); adj[i] = run
        return adj

    pairs = [(a, b) for i, a in enumerate(ORDER) for b in ORDER[i + 1:]]
    dl_rows = []
    for a, b in pairs:
        a1, a2, z, p = delong_test(OOF.label, OOF[a], OOF[b])
        assert abs(a1 - roc_auc_score(OOF.label, OOF[a])) < 1e-9
        dl_rows.append(dict(Model_A=a, Model_B=b, AUROC_A=a1, AUROC_B=a2, Delta=a1 - a2, z=z, p=p))
    delong = pd.DataFrame(dl_rows)
    if len(delong): delong['p_Holm'] = holm(delong.p)
    delong.to_csv(RESULTS_DIR / 'tables/delong_pairwise.csv', index=False)
    print(delong.round(4).to_string(index=False))

    if len(ORDER) >= 2:
        a, b = ORDER[:2]
        ca = OOF_PRED[a].values == OOF.label.values; cb = OOF_PRED[b].values == OOF.label.values
        n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
        p_mc = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        mcnemar = pd.DataFrame([dict(Model_A=a, Model_B=b, A_right_B_wrong=n01, A_wrong_B_right=n10, p_exact=p_mc)])
        mcnemar.to_csv(RESULTS_DIR / 'tables/mcnemar_top2.csv', index=False)
        print(mcnemar.to_string(index=False))

# %% [markdown]
# ## 9. Figures (300 dpi PNG + PDF in `results/figures`)

# %%
if EVAL_READY:
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#666666', 'axes.labelcolor': '#191919', 'xtick.color': '#666666',
                         'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6,
                         'savefig.dpi': 300, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans'})
    PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']      # validated categorical order
    COLOR = {n: PALETTE[i] for i, n in enumerate(MODELS)}                    # colour follows the model, not its rank
    MARKER = {n: m for n, m in zip(MODELS, ['o', 's', '^', 'D', 'P'])}
    LINESTYLE = {n: s for n, s in zip(MODELS, ['-', '--', '-.', '-', ':'])}
    FIG = RESULTS_DIR / 'figures'
    def save(fig, name):
        fig.savefig(FIG / f'{name}.png'); fig.savefig(FIG / f'{name}.pdf'); plt.show() if (IN_COLAB or IN_KAGGLE) else plt.close(fig)

    # Fig. 1 — representative preprocessed cases (2 csPCa+, 2 csPCa−), central lesion / gland slice
    rng = np.random.default_rng(SEED)
    mm = np.load(MM_PATH, mmap_mode='r')
    pos_pool = meta[(meta.label == 1) & (meta.n_lesion_slices > 0)]
    picks = list(pos_pool.sample(min(2, len(pos_pool)), random_state=SEED).itertuples()) + \
            list(meta[meta.label == 0].sample(2, random_state=SEED).itertuples())
    fig, ax = plt.subplots(3, 4, figsize=(8, 6.2))
    for j, r in enumerate(picks):
        ys = SLICE_Y[r.row0:r.row1]
        k = r.row0 + (int(np.median(np.where(ys == 1)[0])) if ys.any() else (r.row1 - r.row0) // 2)
        for c, cname in enumerate(['T2w', 'ADC', 'HBV']):
            a = ax[c, j]; a.imshow(mm[k, c].astype(np.float32), cmap='gray', vmin=-3, vmax=3); a.set_xticks([]); a.set_yticks([])
            a.grid(False)
            for sp_ in a.spines.values(): sp_.set_visible(True); sp_.set_color('#dc3c3d' if r.label else '#0aac23'); sp_.set_linewidth(2)
            if j == 0: a.set_ylabel(cname, fontsize=10)
            if c == 0: a.set_title(('csPCa+' if r.label else 'csPCa−') + f'\n{r.case_id}', fontsize=8)
    fig.suptitle('Representative preprocessed bpMRI inputs (gland-cropped, z-scored)', fontsize=10)
    save(fig, 'fig1_cases'); del mm

    # Fig. 2 — radar (all nine metrics, fold means)
    labels = ['Acc', 'Prec', 'Sens', 'Spec', 'F1', 'F1 (wtd)', 'AUROC', 'MCC', 'Kappa']
    ang = np.linspace(0, 2 * np.pi, len(METRICS), endpoint=False).tolist(); ang += ang[:1]
    fig = plt.figure(figsize=(6, 6)); ax = fig.add_subplot(111, polar=True)
    for n in ORDER:
        v = table1.set_index('Model').loc[n, [f'{m}_mean' for m in METRICS]].astype(float).tolist(); v += v[:1]
        ax.plot(ang, v, color=COLOR[n], lw=2, ls=LINESTYLE[n], marker=MARKER[n], ms=4, label=n)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(labels); ax.set_ylim(0, 1); ax.set_rlabel_position(10)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), frameon=False)
    ax.set_title('Multi-metric comparison (mean over 5 folds)', pad=18)
    save(fig, 'fig2_radar')

    # Fig. 3 — parameters vs pooled AUROC (95% bootstrap CI)
    fig, ax = plt.subplots(figsize=(6, 4))
    pi = pooled.set_index('Model')
    for n in ORDER:
        x, yv = N_PARAMS[n], pi.loc[n, 'AUROC']
        ax.errorbar(x, yv, yerr=[[yv - pi.loc[n, 'AUROC_lo']], [pi.loc[n, 'AUROC_hi'] - yv]], fmt=MARKER[n], ms=9,
                    color=COLOR[n], mec='white', mew=2, capsize=3, lw=1.5)
        ax.annotate(n, (x, yv), xytext=(8, 4), textcoords='offset points', fontsize=8, color='#191919')
    ax.set_xscale('log'); ax.set_xlabel('Parameters (millions, log scale)'); ax.set_ylabel('Pooled out-of-fold AUROC')
    ax.set_title('Parameter count vs AUROC (error bars: 95% bootstrap CI)')
    save(fig, 'fig3_params_vs_auroc')

    # Fig. 4 — heatmap of the full metric matrix (single-hue sequential)
    H = table1.set_index('Model')[[f'{m}_mean' for m in METRICS]].astype(float)
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    im = ax.imshow(H.values, cmap='Blues', vmin=min(0, H.values.min()), vmax=1, aspect='auto')
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels); ax.set_yticks(range(len(H))); ax.set_yticklabels(H.index)
    ax.grid(False)
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            v = H.values[i, j]; ax.text(j, i, f'{v:.3f}', ha='center', va='center', fontsize=8,
                                        color='white' if v > 0.6 else '#191919')
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    ax.set_title('All metrics, mean over 5 folds')
    save(fig, 'fig4_heatmap')

    # Fig. 5 — AUROC, F1, MCC grouped bars with fold SD
    mets = ['AUROC', 'F1', 'MCC']; mcol = ['#257de0', '#f47230', '#00b894']
    fig, ax = plt.subplots(figsize=(8, 3.8)); w = 0.26; xs = np.arange(len(ORDER))
    for k, (m, c) in enumerate(zip(mets, mcol)):
        mu = table1[f'{m}_mean'].values; sd = table1[f'{m}_sd'].values
        ax.bar(xs + (k - 1) * w, mu, w - 0.02, color=c, label=m, yerr=sd, capsize=2, error_kw=dict(lw=0.8, ecolor='#666666'))
    ax.set_xticks(xs); ax.set_xticklabels(ORDER, fontsize=8); ax.set_ylabel('Score (mean ± SD over folds)')
    ax.legend(frameon=False, ncol=3, loc='upper right'); ax.set_title('AUROC, F1 and MCC by backbone'); ax.grid(axis='x', visible=False)
    save(fig, 'fig5_auroc_f1_mcc')

    # Fig. 6 — pooled ROC curves
    fig, ax = plt.subplots(figsize=(5, 5))
    for n in ORDER:
        fpr, tpr, _ = roc_curve(OOF.label, OOF[n])
        ax.plot(fpr, tpr, color=COLOR[n], ls=LINESTYLE[n], lw=2, label=f'{n} (AUROC {pi.loc[n, "AUROC"]:.3f})')
    ax.plot([0, 1], [0, 1], color='#bbbbbb', lw=1, ls=':')
    ax.set_xlabel('1 − Specificity'); ax.set_ylabel('Sensitivity'); ax.set_aspect('equal')
    ax.legend(frameon=False, loc='lower right', fontsize=7.5); ax.set_title('Pooled out-of-fold ROC curves')
    save(fig, 'fig6_roc')

    # Fig. 7 — pooled confusion matrices at the per-fold Youden thresholds
    fig, axs = plt.subplots(1, len(ORDER), figsize=(2.3 * len(ORDER), 2.6))
    for a, n in zip(np.atleast_1d(axs), ORDER):
        r = pi.loc[n]; cm = np.array([[r.TN, r.FP], [r.FN, r.TP]])
        a.imshow(cm, cmap='Blues'); a.grid(False)
        for i in range(2):
            for j in range(2): a.text(j, i, int(cm[i, j]), ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else '#191919')
        a.set_xticks([0, 1]); a.set_xticklabels(['pred −', 'pred +']); a.set_yticks([0, 1]); a.set_yticklabels(['true −', 'true +'])
        a.set_title(n, fontsize=8)
    fig.suptitle('Confusion matrices (pooled out-of-fold, per-fold Youden thresholds)', fontsize=9)
    save(fig, 'fig7_confusion')
    print('figures ->', FIG)

# %% [markdown]
# ## 10. (Optional) Hybrid-specific hyperparameter sweep
# Section 4.6 of the paper asks for it. Selection uses **inner-validation AUROC only** (never the test folds), so the
# re-run hybrid can be reported alongside the shared-configuration one without leakage. Set `RUN_SWEEP = True`.

# %%
RUN_SWEEP = False
SWEEP = [dict(lr_bb=lb, lr_head=lh, fusion_dropout=d) for lb in (2e-5, 5e-5, 1e-4) for lh in (2e-4, 5e-4, 1e-3) for d in (0.1, 0.3)]
HYB = 'Hybrid CNN–Transformer'
if RUN_SWEEP and EVAL_READY:   # (uses the metric helpers from Section 7)
    scores = []
    for i, ov in enumerate(SWEEP):
        cfg = MODELS[HYB] | ov
        r = train_one(HYB, 0, cfg, tag=f'sweep{i:02d}')          # fold 0, inner-val only for selection
        scores.append(dict(**ov, innerval_auc=r['innerval_auc']))
    sweep_df = pd.DataFrame(scores).sort_values('innerval_auc', ascending=False)
    sweep_df.to_csv(RESULTS_DIR / 'tables/hybrid_sweep_fold0_innerval.csv', index=False)
    best_cfg = MODELS[HYB] | sweep_df.iloc[0][['lr_bb', 'lr_head', 'fusion_dropout']].to_dict()
    print('selected:', best_cfg)
    tuned = [train_one(HYB, f, best_cfg, tag='Hybrid_tuned') for f in range(N_FOLDS)]
    tm = pd.DataFrame([binary_metrics(r['test_y'], r['test_scores'], r['threshold']) for r in tuned])
    print('Hybrid (tuned) mean over folds:\n', tm[METRICS].agg(['mean', 'std']).T.round(4))
    tm.to_csv(RESULTS_DIR / 'tables/hybrid_tuned_per_fold.csv', index=False)

# %% [markdown]
# ## 11. Package results
# Zips tables, figures, per-run predictions and the config into `results.zip` on Drive (send this back to write the
# Results/Discussion).

# %%
runs = [json.load(open(p)) for p in sorted((RESULTS_DIR / 'runs').glob('*.json'))]
train_time = pd.DataFrame([dict(Model=r['model'], Fold=r['fold'], minutes=r['train_seconds'] / 60,
                                epochs=sum(h['stage'] == 'finetune' for h in r['history']),
                                best_innerval_auc=r['innerval_auc']) for r in runs])
train_time.to_csv(RESULTS_DIR / 'tables/training_log.csv', index=False)
zpath = RESULTS_DIR.parent / ('results_debug.zip' if DEBUG else 'results.zip')
with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in RESULTS_DIR.rglob('*'):
        if p.is_file() and 'checkpoints' not in p.parts:
            z.write(p, p.relative_to(RESULTS_DIR.parent))
print('wrote', zpath, f'({zpath.stat().st_size/1e6:.1f} MB)')

# %% [markdown]
# ## 12. Kaggle auto-continue: save everything and start the next session

# %%
if AUTO_OK:
    all_done = n_runs_done() == len(MODELS) * N_FOLDS
    progress = n_runs_done() > START_RUNS or n_zips_done() > START_ZIPS
    STATE['noprogress_streak'] = 0 if progress else STATE.get('noprogress_streak', 0) + 1
    STATE.setdefault('history', []).append(dict(session=STATE['session'], device=DEVICE, runs=n_runs_done(),
                                                zips=n_zips_done(), minutes=round((time.time() - SESSION_START) / 60)))
    save_cache_state()
    save_results_state()
    reason = None
    if all_done:                                  reason = 'ALL 25 RUNS COMPLETE - chain finished'
    elif not IS_BATCH:                            reason = 'interactive session - start the next one with Save & Run All'
    elif STATE['session'] >= MAX_SESSIONS:        reason = f'MAX_SESSIONS ({MAX_SESSIONS}) reached'
    elif STATE['noprogress_streak'] >= 2:         reason = 'no progress in the last two sessions - check the log'
    if reason:
        print('NOT starting another session:', reason)
    else:
        ok = all(ds_wait_ready(n) for n in (DS_AUTH, DS_CACHE, DS_RESULTS) if ds_status(n) is not None)
        ref = f'{KAGGLE_USER}/{NOTEBOOK_SLUG}' if NOTEBOOK_SLUG else None
        if ref is None:
            rc, out = kcli('kernels', 'list', '-m', '-s', 'picai', '-v', timeout=120)
            refs = [l.split(',')[0] for l in out.splitlines()[1:] if l.startswith(KAGGLE_USER + '/')]
            ref = refs[0] if len(refs) == 1 else next((r for r in refs if 'cnn-vit-hybrid' in r), None)
        if not ok:
            print('NOT starting another session: saved state is not ready on Kaggle yet. Run Save & Run All yourself.')
        elif ref is None:
            print('NOT starting another session: could not identify this notebook - set NOTEBOOK_SLUG in this cell.')
        else:
            d = STATE_TMP / 'push'; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
            rc, out = kcli('kernels', 'pull', ref, '-p', d, '-m')
            if rc == 0:
                mp = d / 'kernel-metadata.json'; md = json.load(open(mp))
                md.update(enable_gpu=True, enable_internet=True, is_private=True)
                md['dataset_sources'] = sorted(set(md.get('dataset_sources') or []) | {ds_id(DS_AUTH)})
                json.dump(md, open(mp, 'w'), indent=1)
                rc, out = kcli('kernels', 'push', '-p', d, '--accelerator', ACCELERATOR)
                if rc and 'accelerator' in out.lower():
                    rc, out = kcli('kernels', 'push', '-p', d)
            print(('STARTED the next session (' + ref + '). Check Your Work -> Code for the new version.') if rc == 0
                  else 'FAILED to start the next session - run Save & Run All yourself. ' + out[-500:])
