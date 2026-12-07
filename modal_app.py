"""Run the PI-CAI benchmark on Modal (https://modal.com), nothing to keep open.

One-time setup (on your computer):
    pip install modal
    python -m modal setup

Run everything (preprocessing on CPUs, then training on a T4), detached so you can close the terminal:
    modal run --detach modal_app.py

Cheaper but slower GPU:  PICAI_GPU=T4 modal run --detach modal_app.py
Only one stage:   modal run --detach modal_app.py --stage preprocess   (or --stage train)
5-minute test:    modal run modal_app.py --debug
Watch progress:   https://modal.com/apps  (click the app -> logs)
Get the results:  modal volume get picai-benchmark results.zip .

Everything is kept in the Modal Volume "picai-benchmark" and committed every 10 minutes, so if a run stops for any
reason, run the same command again and it continues where it left off.
"""
import os
import subprocess
import threading

import modal

GPU = os.environ.get('PICAI_GPU', 'A100')   # e.g. PICAI_GPU=T4 for the cheapest run

app = modal.App('picai-benchmark')
vol = modal.Volume.from_name('picai-benchmark', create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version='3.11')
    .apt_install('git', 'wget')
    .pip_install('torch==2.5.1', 'torchvision==0.20.1', 'timm==1.0.15', 'SimpleITK', 'scikit-learn', 'scipy',
                 'pandas', 'matplotlib', 'numpy<2.3', 'tabulate')
    .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'picai_benchmark.py'),
                    '/root/picai_benchmark.py')
)
VOLUMES = {'/data': vol}
DAY = 24 * 3600


def _run(prep_workers, debug=False, loader_workers=2):
    env = dict(os.environ, PICAI_DRIVE='/data', PICAI_WORK='/tmp/picai_work', MPLBACKEND='Agg',
               PICAI_PREP_WORKERS=str(prep_workers), PICAI_NUM_WORKERS=str(loader_workers),
               PICAI_BUDGET_H='22.5')           # stop starting new work before Modal's 24 h limit
    if debug:
        env['PICAI_DEBUG'] = '1'
    stop = threading.Event()

    def committer():                           # persist progress regularly, not only at the end
        while not stop.wait(600):
            try:
                vol.commit()
            except Exception as e:             # never let a commit problem kill the run
                print('volume commit failed:', e, flush=True)

    threading.Thread(target=committer, daemon=True).start()
    try:
        subprocess.run(['python', '-u', '/root/picai_benchmark.py'], env=env, check=True)
    finally:
        stop.set()
        vol.commit()


@app.function(image=image, cpu=32, memory=128 * 1024, ephemeral_disk=150 * 1024, volumes=VOLUMES, timeout=DAY)
def preprocess(debug: bool = False):
    """Download PI-CAI and preprocess all 1,500 studies on 32 cores (no GPU; training is skipped automatically)."""
    _run(prep_workers=64, debug=debug)


@app.function(image=image, gpu=GPU, cpu=8, memory=48 * 1024, ephemeral_disk=100 * 1024, volumes=VOLUMES,
              timeout=DAY)
def train(debug: bool = False):
    """Train/evaluate all 5 backbones x 5 folds (also finishes any missing preprocessing first)."""
    _run(prep_workers=16, debug=debug, loader_workers=6)


@app.function(image=image, timeout=DAY)
def pipeline(stage: str = 'all', debug: bool = False):
    if stage in ('all', 'preprocess'):
        preprocess.remote(debug)
    if stage in ('all', 'train'):
        train.remote(debug)


@app.local_entrypoint()
def main(stage: str = 'all', debug: bool = False):
    assert stage in ('all', 'preprocess', 'train'), "--stage must be all, preprocess or train"
    pipeline.remote(stage, debug)
    print('Finished. Download the results with:  modal volume get picai-benchmark '
          + ('debug/results_debug.zip' if debug else 'results.zip') + ' .')
