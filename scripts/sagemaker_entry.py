"""Runs inside a SageMaker training job; scripts/sagemaker_launch.py starts it.

It starts on the container's own Python, so it uses the standard library only.
It unpacks the H&E tiles to local disk, installs the packages pinned in
uv.lock (with uv's own Python 3.11, as on our Macs), then runs scripts.train
with the job's arguments. Outputs go to /opt/ml/checkpoints, which SageMaker
copies to S3 while the job runs.
"""

import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("SM_CHANNEL_DATA", "/opt/ml/input/data/data"))
TILES = Path("/opt/ml/input/tiles")
OUT = Path("/opt/ml/checkpoints")


def train_command(args, data=DATA, tiles=TILES, out=OUT):
    """scripts.train with the job's arguments; data paths and output are fixed, workers default to 4."""
    return [
        sys.executable, "-m", "uv", "run", "--frozen", "python", "-m", "scripts.train",
        "--workers", "4", *args,
        "--tiles", str(tiles), "--labels", str(data / "labels"),
        "--scores", str(data / "HER2match_scores.csv"), "--out", str(out),
    ]


def uv_env(environ=os.environ):
    """The job's environment without PYTHONPATH and PYTHONHOME.

    SageMaker points PYTHONPATH at the container's Python 3.13 library, which
    breaks uv's Python 3.11 (first check job, 2026-11-09).
    """
    return {k: v for k, v in environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}


def step(name, start):
    print(f"[entry] {name}: {time.time() - start:.0f} s", flush=True)


def main():
    start = time.time()
    subprocess.run(["nvidia-smi"], check=False)
    if not (TILES / "HE").is_dir():
        with tarfile.open(DATA / "he_tiles.tar") as tar:
            tar.extractall(TILES, filter="data")
    step("tiles unpacked", start)
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "uv"], check=True)
    subprocess.run([sys.executable, "-m", "uv", "sync", "--frozen"], cwd=CODE, env=uv_env(), check=True)
    step("packages installed", start)
    subprocess.run(train_command(sys.argv[1:]), cwd=CODE, env=uv_env(), check=True)
    step("training done", start)


if __name__ == "__main__":
    main()
