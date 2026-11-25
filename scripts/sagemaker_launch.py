"""Launch a training run as a SageMaker training job on AWS.

Our EC2 GPU quota is 0, so runs go through SageMaker training jobs on one
ml.g6.xlarge (NVIDIA L4), billed only while a job runs (docs/project-brief.md,
"Training"). Run from the repo root with everything committed, after
`aws login --profile her2`:

    uv run python -m scripts.sagemaker_launch --arm A --max-steps 300   # short check
    uv run python -m scripts.sagemaker_launch --arm A --epochs 20
    uv run python -m scripts.sagemaker_launch --arm D --base A --moran-weight 1 --stats-weight 1
    uv run python -m scripts.sagemaker_launch --arm C --max-steps 300   # UNI2-h

UNI2-h's weights are gated on Hugging Face, so a UNI2-h job (arm C, or arm D
on C) gets only the name of the AWS secret that holds Suraj's read-only
Hugging Face token, never the token itself; sagemaker_entry.py reads the
secret when the job starts. The weights download from Hugging Face into the
job and are never copied elsewhere.

The code at HEAD is packed and uploaded, and the job runs
scripts/sagemaker_entry.py, which installs the uv.lock packages and calls
scripts.train with the arguments given here. The run's files (log.jsonl,
best.pt, val_predictions.npz) are copied to s3://<bucket>/runs/<job>/ while it
runs; the launcher prints the commands to follow the log and fetch them. Every
job is stopped after --max-hours.

One-time AWS setup, done 2026-11-09 in us-east-1: bucket her2patch-<account>
holding data/he_tiles.tar (the H&E tiles folder as a tar), data/labels/ and
data/HER2match_scores.csv; IAM role her2patch-sagemaker, which SageMaker
assumes to read and write that bucket. Added 2026-11-10: secret
her2patch/hf-token (the Hugging Face token, stored by Suraj) and the role's
policy her2patch-hf-token, which can read that one secret only.
"""

import argparse
import json
import re
import subprocess
import tempfile
from datetime import datetime, timezone

from her2patch.models import UNI2H
from scripts.train import COMMIT_ENV, base_arm, resolve_encoder, run_name as train_run_name

IMAGE = "763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training:2.10.0-gpu-py313-cu130-ubuntu22.04-sagemaker"
ROLE = "her2patch-sagemaker"
ENTRY = "scripts/sagemaker_entry.py"
HF_SECRET = "her2patch/hf-token"
HF_HOME = "/opt/ml/input/hf"  # on the job's 50 GB volume


def run(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def job_name(run_name, now):
    """Run name plus UTC time; SageMaker allows letters, digits and hyphens, up to 63 characters."""
    name = f"{run_name}-{now:%Y%m%d-%H%M%S}"
    if not re.fullmatch(r"[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}", name):
        raise ValueError(f"not a valid SageMaker job name: {name}")
    return name


def launch_encoder(arm, base, encoder):
    """The encoder a job uses: as scripts.train resolves it, so a bad arm, base or encoder fails before launch."""
    return resolve_encoder(base_arm(arm, base), encoder)


def job_environment(encoder, commit):
    """Environment variables for the job: the code's commit, and for UNI2-h the secret's name (not the token)
    and where weights go."""
    env = {COMMIT_ENV: commit}
    if encoder == UNI2H:
        env.update({"HF_TOKEN_SECRET": HF_SECRET, "HF_HOME": HF_HOME})
    return env


def training_request(job, train_args, bucket, role_arn, code_uri, region, instance, max_hours, commit,
                     environment=None):
    """The create-training-job request. Hyperparameters are JSON strings, as SageMaker's script mode expects."""
    hyperparameters = {
        "sagemaker_program": ENTRY,
        "sagemaker_submit_directory": code_uri,
        "sagemaker_region": region,
        **train_args,
    }
    request = {
        "TrainingJobName": job,
        "AlgorithmSpecification": {"TrainingImage": IMAGE, "TrainingInputMode": "File"},
        "RoleArn": role_arn,
        "HyperParameters": {k: json.dumps(v) for k, v in hyperparameters.items()},
        "InputDataConfig": [{
            "ChannelName": "data",
            "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": f"s3://{bucket}/data/",
                                            "S3DataDistributionType": "FullyReplicated"}},
        }],
        "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/output/"},
        "CheckpointConfig": {"S3Uri": f"s3://{bucket}/runs/{job}/", "LocalPath": "/opt/ml/checkpoints"},
        "ResourceConfig": {"InstanceType": instance, "InstanceCount": 1, "VolumeSizeInGB": 50},
        "StoppingCondition": {"MaxRuntimeInSeconds": int(max_hours * 3600)},
        "Tags": [{"Key": "project", "Value": "her2patch"}, {"Key": "commit", "Value": commit}],
    }
    if environment:
        request["Environment"] = environment
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--arm", choices=("A", "B", "C", "D"), default="A")
    parser.add_argument("--base", choices=("A", "B", "C"), default=None, help="arm D: the baseline arm it retrains")
    parser.add_argument("--moran-weight", type=float, default=0.0, help="as in scripts.train")
    parser.add_argument("--stats-weight", type=float, default=0.0, help="as in scripts.train")
    parser.add_argument("--warmup-epochs", type=int, default=2, help="as in scripts.train")
    parser.add_argument("--window", type=int, default=5, help="as in scripts.train")
    parser.add_argument("--spread", choices=("sd", "var"), default="sd", help="as in scripts.train")
    parser.add_argument("--moran-variance", choices=("own", "real"), default="own", help="as in scripts.train")
    parser.add_argument("--min-window", type=int, default=3, help="as in scripts.train")
    parser.add_argument("--moran-form", choices=("local", "global"), default="local", help="as in scripts.train")
    parser.add_argument("--loss-input", choices=("raw", "clipped"), default="raw", help="as in scripts.train")
    parser.add_argument("--select", choices=("val_mse", "val_loss"), default="val_mse", help="as in scripts.train")
    parser.add_argument("--encoder", default=None, help="as in scripts.train")
    parser.add_argument("--size", type=int, choices=(448, 224), default=448)
    parser.add_argument("--balance", choices=("sample", "loss"), default="sample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--patience", type=int, default=5, help="as in scripts.train; 0 turns it off")
    parser.add_argument("--min-epochs", type=int, default=10, help="as in scripts.train")
    parser.add_argument("--instance", default="ml.g6.xlarge")
    parser.add_argument("--max-hours", type=float, default=12)
    parser.add_argument("--profile", default="her2")
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()
    try:
        args.encoder = launch_encoder(args.arm, args.base, args.encoder)
    except ValueError as e:
        raise SystemExit(str(e))

    if run("git", "status", "--porcelain"):
        raise SystemExit("commit or stash your changes first: the job runs the code at HEAD")
    aws = ["aws", "--profile", args.profile, "--region", args.region]
    account = run(*aws, "sts", "get-caller-identity", "--query", "Account", "--output", "text")
    bucket = f"her2patch-{account}"
    commit = run("git", "rev-parse", "--short", "HEAD")

    train_args = {"arm": args.arm, "encoder": args.encoder, "size": args.size, "balance": args.balance,
                  "seed": args.seed, "epochs": args.epochs, "patience": args.patience,
                  "min-epochs": args.min_epochs}
    if args.max_steps:
        train_args["max-steps"] = args.max_steps
    if args.arm == "D":
        train_args.update({"base": args.base, "moran-weight": args.moran_weight, "stats-weight": args.stats_weight,
                           "warmup-epochs": args.warmup_epochs, "window": args.window, "spread": args.spread,
                           "moran-variance": args.moran_variance, "min-window": args.min_window,
                           "moran-form": args.moran_form, "loss-input": args.loss_input})
    train_args["select"] = args.select
    job = job_name(train_run_name(args), datetime.now(timezone.utc))

    code_uri = f"s3://{bucket}/code/{commit}.tar.gz"
    with tempfile.NamedTemporaryFile(suffix=".tar.gz") as archive:
        run("git", "archive", "--format=tar.gz", "-o", archive.name, "HEAD")
        run(*aws, "s3", "cp", "--quiet", archive.name, code_uri)

    request = training_request(job, train_args, bucket, f"arn:aws:iam::{account}:role/{ROLE}", code_uri,
                               args.region, args.instance, args.max_hours, commit,
                               environment=job_environment(args.encoder, commit))
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump(request, f)
        f.flush()
        run(*aws, "sagemaker", "create-training-job", "--cli-input-json", f"file://{f.name}")

    profile = f"--profile {args.profile} --region {args.region}"
    print(f"started {job} on {args.instance} (commit {commit}, stops after {args.max_hours} h)")
    print(f"  status: aws sagemaker describe-training-job --training-job-name {job} "
          f"--query '[TrainingJobStatus,SecondaryStatus]' {profile}")
    print(f"  log:    aws logs tail /aws/sagemaker/TrainingJobs --log-stream-name-prefix {job} --follow {profile}")
    print(f"  fetch:  aws s3 sync s3://{bucket}/runs/{job}/ runs/{job}/ {profile}")
    print(f"  stop:   aws sagemaker stop-training-job --training-job-name {job} {profile}")


if __name__ == "__main__":
    main()
