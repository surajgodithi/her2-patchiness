"""Launch one EC2 GPU instance that trains a queue of runs, copies them to S3, then terminates itself.

Run from the repo root with everything committed, after `aws login --profile her2`:

    uv run python -m scripts.ec2_launch --run "--arm D --base A --moran-weight 0.01 --max-steps 300" --max-hours 1
    uv run python -m scripts.ec2_launch --run "--arm D --base A --moran-weight 0 --stats-weight 0.3" \\
        --run "--arm D --base A --moran-weight 0 --stats-weight 1" --max-hours 5

Each --run is the arguments of scripts.train for one run; they train one after another on one g6.xlarge
(one NVIDIA L4, as on SageMaker; our EC2 G quota of 4 vCPUs fits exactly one). The startup script is
scripts/ec2_user_data.sh. Run files land in s3://<bucket>/runs/<run name>-<UTC time>/<run name>/, the same
layout as SageMaker jobs, and the instance's log in s3://<bucket>/ec2/<instance id>.log. The instance
shuts down, and so terminates, when its queue ends, when anything fails, or after --max-hours, whichever
comes first. Runs on arm C (or D on C) get the name of the Hugging Face token secret, never the token.

Each --predict is a finished run's S3 folder under runs/ (<job>/<name>) followed by scripts.predict
arguments; after the training queue, the instance fetches that run's best.pt, predicts, and copies the
predictions_<split>.npz back into the same S3 folder:

    uv run python -m scripts.ec2_launch --max-hours 3 \\
        --predict "C-uni2h-448-sample-s1-20261111-181026/C-uni2h-448-sample-s1 --arm C --split test --final"

One-time AWS setup, done 2026-11-24 in us-east-1: IAM role and instance profile her2patch-ec2, which EC2
assumes; its inline policy her2patch-ec2 can list the bucket, read and write its objects, and read the
secret her2patch/hf-token.
"""

import argparse
import re
import shlex
import subprocess
from pathlib import Path

from scripts.sagemaker_launch import HF_SECRET

PROFILE_ROLE = "her2patch-ec2"
AMI_PARAMETER = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id"
USER_DATA = Path(__file__).with_name("ec2_user_data.sh")
SAFE_ARG = re.compile(r"[A-Za-z0-9_.=+-]+")
RUN_FOLDER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")


class Failed(Exception):
    pass


def run(*cmd):
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode:
        raise Failed(f"{' '.join(cmd[:6])} ... failed: {done.stderr.strip()}")
    return done.stdout.strip()


def launch_in_some_zone(subnets, launch):
    """Try each subnet in turn until one has capacity; launch(subnet) returns the instance id."""
    errors = []
    for subnet in subnets:
        try:
            return launch(subnet)
        except Failed as e:
            if "InsufficientInstanceCapacity" not in str(e):
                raise
            errors.append(subnet)
            print(f"no capacity in {subnet}, trying the next zone")
    raise Failed(f"no capacity in any of {errors}")


def check_runs(runs):
    """Each run's arguments, split; only plain tokens, so a line cannot inject shell into the startup script."""
    split = [shlex.split(r) for r in runs]
    for args in split:
        bad = [a for a in args if not SAFE_ARG.fullmatch(a)]
        if not args or bad:
            raise ValueError(f"run arguments must be plain tokens, got {args!r}")
        if any(a in ("--out", "--tiles", "--labels", "--scores", "--workers") for a in args):
            raise ValueError("the startup script sets --out, --tiles, --labels, --scores and --workers")
    return split


def check_predicts(predicts):
    """Each prediction's run folder (<job>/<name>) and scripts.predict arguments, split and checked as for runs."""
    split = [shlex.split(p) for p in predicts]
    for args in split:
        if not args or not RUN_FOLDER.fullmatch(args[0]):
            raise ValueError(f"a prediction starts with a run folder <job>/<name>, got {args!r}")
        check_runs([" ".join(args[1:])])
    return split


def needs_hf_token(split_runs):
    """True when any run (or prediction, given its arguments) uses UNI2-h: arm C, or arm D with --base C."""
    for args in split_runs:
        pairs = dict(zip(args, args[1:]))
        if pairs.get("--arm") == "C" or (pairs.get("--arm") == "D" and pairs.get("--base") == "C"):
            return True
    return False


def user_data(template, bucket, commit, max_hours, split_runs, split_predicts=()):
    """The startup script with its settings prepended as shell variables."""
    uni2h = needs_hf_token(split_runs) or needs_hf_token([args[1:] for args in split_predicts])
    settings = {"BUCKET": bucket, "COMMIT": commit, "MAX_MINUTES": str(int(max_hours * 60)),
                "HF_SECRET": HF_SECRET if uni2h else "",
                "RUNS": "\n".join(" ".join(args) for args in split_runs),
                "PREDICTS": "\n".join(" ".join(args) for args in split_predicts)}
    lines = [f"{k}={shlex.quote(v)}" for k, v in settings.items()]
    body = template.split("\n", 1)[1]  # drop the template's own #! line
    return "#!/bin/bash\n" + "\n".join(lines) + "\n" + body


def instance_request(ami, instance, subnet, data_file, name):
    """Arguments for `aws ec2 run-instances`: terminate on shutdown, 100 GB disk, IMDSv2 only, tagged.

    The startup script is passed as a file; the AWS CLI base64-encodes it.
    """
    return ["ec2", "run-instances", "--image-id", ami, "--instance-type", instance, "--count", "1",
            "--subnet-id", subnet,
            "--iam-instance-profile", f"Name={PROFILE_ROLE}",
            "--instance-initiated-shutdown-behavior", "terminate",
            "--metadata-options", "HttpTokens=required,HttpEndpoint=enabled",
            "--block-device-mappings",
            '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":100,"VolumeType":"gp3","DeleteOnTermination":true}}]',
            "--tag-specifications",
            f"ResourceType=instance,Tags=[{{Key=project,Value=her2patch}},{{Key=Name,Value={name}}}]",
            "--user-data", f"file://{data_file}",
            "--query", "Instances[0].InstanceId", "--output", "text"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", action="append", default=[], help="scripts.train arguments for one run")
    parser.add_argument("--predict", action="append", default=[],
                        help="a finished run's S3 folder <job>/<name>, then scripts.predict arguments")
    parser.add_argument("--max-hours", type=float, required=True, help="the instance shuts down after this")
    parser.add_argument("--instance", default="g6.xlarge")
    parser.add_argument("--subnet", default=None, help="default: try each default subnet that offers the type")
    parser.add_argument("--profile", default="her2")
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()
    if not args.run and not args.predict:
        parser.error("give at least one --run or --predict")
    try:
        split_runs = check_runs(args.run)
        split_predicts = check_predicts(args.predict)
        launch(args, split_runs, split_predicts)
    except (ValueError, Failed) as e:
        raise SystemExit(str(e))


def launch(args, split_runs, split_predicts):
    """Upload the code at HEAD and start one instance with the startup script; print how to follow it."""
    if run("git", "status", "--porcelain"):
        raise SystemExit("commit or stash your changes first: the instance runs the code at HEAD")
    aws = ["aws", "--profile", args.profile, "--region", args.region]
    account = run(*aws, "sts", "get-caller-identity", "--query", "Account", "--output", "text")
    bucket = f"her2patch-{account}"
    commit = run("git", "rev-parse", "--short", "HEAD")
    code_uri = f"s3://{bucket}/code/{commit}.tar.gz"
    archive = Path(run("mktemp", "-d")) / f"{commit}.tar.gz"
    run("git", "archive", "--format=tar.gz", "-o", str(archive), "HEAD")
    run(*aws, "s3", "cp", "--quiet", str(archive), code_uri)

    ami = run(*aws, "ssm", "get-parameter", "--name", AMI_PARAMETER, "--query", "Parameter.Value", "--output", "text")
    zones = run(*aws, "ec2", "describe-instance-type-offerings", "--location-type", "availability-zone",
                "--filters", f"Name=instance-type,Values={args.instance}", "--query", "InstanceTypeOfferings[].Location",
                "--output", "text").split()
    subnets = [args.subnet] if args.subnet else run(
        *aws, "ec2", "describe-subnets", "--filters", "Name=default-for-az,Values=true",
        f"Name=availability-zone,Values={','.join(zones)}", "--query", "Subnets[].SubnetId", "--output", "text").split()
    data = user_data(USER_DATA.read_text(), bucket, commit, args.max_hours, split_runs, split_predicts)
    name = f"her2patch-{commit}-{len(split_runs)}runs-{len(split_predicts)}predicts"
    data_file = archive.parent / "user_data.sh"
    data_file.write_text(data)
    instance = launch_in_some_zone(
        subnets, lambda subnet: run(*aws, *instance_request(ami, args.instance, subnet, data_file, name)))

    flags = f"--profile {args.profile} --region {args.region}"
    print(f"started {instance} ({args.instance}, {ami}, commit {commit}, {len(split_runs)} runs, {len(split_predicts)} predictions, "
          f"shuts down after {args.max_hours:g} h)")
    print(f"  state: aws ec2 describe-instances --instance-ids {instance} "
          f"--query 'Reservations[0].Instances[0].State.Name' --output text {flags}")
    print(f"  log:   aws s3 cp s3://{bucket}/ec2/{instance}.log - {flags}")
    print(f"  runs:  aws s3 ls s3://{bucket}/runs/ {flags}")
    print(f"  stop:  aws ec2 terminate-instances --instance-ids {instance} {flags}")


if __name__ == "__main__":
    main()
