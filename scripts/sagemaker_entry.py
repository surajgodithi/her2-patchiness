"""Runs inside a SageMaker training job; scripts/sagemaker_launch.py starts it.

It starts on the container's own Python, so it uses the standard library only.
It unpacks the H&E tiles to local disk, installs the packages pinned in
uv.lock (with uv's own Python 3.11, as on our Macs), then runs scripts.train
with the job's arguments. Outputs go to /opt/ml/checkpoints, which SageMaker
copies to S3 while the job runs. For UNI2-h jobs the launcher sets
HF_TOKEN_SECRET, and the Hugging Face token is read from that AWS secret and
given to training as HF_TOKEN; it is never printed. That read uses boto3,
which the SageMaker container ships with (the only non-standard import).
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


def nvidia_lib_dirs(venv=CODE / ".venv"):
    """Folders of the NVIDIA libraries (CUDA, cuDNN) that uv installed with torch."""
    return sorted({str(p.parent) for p in venv.glob("lib/python*/site-packages/nvidia/**/lib*.so*")})


def uv_env(environ=os.environ, lib_dirs=()):
    """The job's environment, cleaned of the container's own Python and CUDA paths.

    SageMaker points PYTHONPATH at the container's Python 3.13 library, which
    breaks uv's Python 3.11 (first check job, 2026-11-09), and the container's
    LD_LIBRARY_PATH left cuDNN unable to load its own parts (second check job).
    LD_LIBRARY_PATH is set to the NVIDIA folders installed with torch instead.
    """
    env = {k: v for k, v in environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH")}
    if lib_dirs:
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs)
    return env


def secret_string(name):
    """The value of an AWS Secrets Manager secret, read with the container's boto3 and the job's role."""
    import boto3
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
    return boto3.client("secretsmanager", region_name=region).get_secret_value(SecretId=name)["SecretString"]


def hf_token_env(environ=os.environ, fetch=secret_string):
    """{"HF_TOKEN": token} when the job names a Hugging Face token secret (UNI2-h jobs), else {}."""
    name = environ.get("HF_TOKEN_SECRET")
    return {"HF_TOKEN": fetch(name)} if name else {}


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
    env = uv_env(lib_dirs=nvidia_lib_dirs())
    print(f"[entry] container LD_LIBRARY_PATH: {os.environ.get('LD_LIBRARY_PATH', '')}", flush=True)
    print(f"[entry] training LD_LIBRARY_PATH: {env.get('LD_LIBRARY_PATH', '')}", flush=True)
    token = hf_token_env()
    if token:
        env.update(token)
        step("Hugging Face token read from the AWS secret", start)
    subprocess.run(train_command(sys.argv[1:]), cwd=CODE, env=env, check=True)
    step("training done", start)


if __name__ == "__main__":
    main()
