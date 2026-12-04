#!/usr/bin/env python3
"""Download the HCP-YA inputs for ingress2qsirecon and QSIRecon HSVS."""

import argparse
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory


BUCKET = "hcp-openaccess"
PREFIX = "HCP_1200/"
REGION = "us-east-1"
DESTINATION = Path("/home/jc4557/scratch/hcpya/bids")
FREESURFER_DESTINATION = DESTINATION.parent / "freesurfer"
CREDENTIALS_FILE = Path.home() / ".aws" / "credentials"

# PennLINC/ingress2qsirecon at ce140452b4ed5b89729939b18361b5cf64f35d5c
# PIPELINE_INFO["hcpya"]["files"], with paths relative to a subject directory.
SUBJECT_FILES = (
    "T1w/Diffusion/bvals",
    "T1w/Diffusion/bvecs",
    "T1w/Diffusion/data.nii.gz",
    "T1w/T1w_acpc_dc_restore_brain.nii.gz",
    "T1w/brainmask_fs.nii.gz",
    "MNINonLinear/xfms/acpc_dc2standard.nii.gz",
    "MNINonLinear/xfms/standard2acpc_dc.nii.gz",
    "MNINonLinear/T1w_restore_brain.nii.gz",
)

# PennLINC/qsirecon at 5c71312ddf901ad4add2b8f9146c344ba6bc3ae6
# HSV_REQUIREMENTS in workflows/recon/anatomical.py, relative to the FreeSurfer subject.
FREESURFER_FILES = (
    "mri/aparc+aseg.mgz",
    "mri/brainmask.mgz",
    "mri/norm.mgz",
    "mri/transforms/talairach.xfm",
    "surf/lh.white",
    "surf/lh.pial",
    "surf/rh.white",
    "surf/rh.pial",
    # QSIRecon also registers these FreeSurferSource outputs to the anatomical or DWI reference.
    "mri/brain.mgz",
    "mri/aseg.mgz",
)


def discover_subjects(s3):
    """List only the immediate subject prefixes under HCP_1200/."""
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=PREFIX, Delimiter="/"):
        for entry in page.get("CommonPrefixes", []):
            subject = entry["Prefix"][len(PREFIX) : -1]
            if subject.isascii() and subject.isdecimal():
                yield subject


def sync_file(s3, relative_path, destination, args, transfer_config):
    key = PREFIX + relative_path
    size = s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"]

    if not args.force and destination.is_file() and destination.stat().st_size == size:
        return "skipped"
    if args.dry_run:
        return "planned"

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".hcpya-", dir=destination.parent) as staging:
        temporary_file = Path(staging) / destination.name
        s3.download_file(BUCKET, key, str(temporary_file), Config=transfer_config)
        if temporary_file.stat().st_size != size:
            raise OSError(f"Size mismatch for {relative_path} (expected {size} bytes)")
        temporary_file.replace(destination)
    return "downloaded"


def sync_subject(s3, subject, args, transfer_config):
    from botocore.exceptions import BotoCoreError, ClientError

    counts = Counter()
    messages = []
    files = []
    if not args.freesurfer_only:
        files.extend(
            (f"{subject}/{path}", args.destination / subject / path)
            for path in SUBJECT_FILES
        )
    freesurfer_root = FREESURFER_DESTINATION / f"sub-{subject}"
    files.extend(
        (f"{subject}/T1w/{subject}/{path}", freesurfer_root / path)
        for path in FREESURFER_FILES
    )
    for relative_path, destination in files:
        try:
            status = sync_file(s3, relative_path, destination, args, transfer_config)
            counts[status] += 1
            if args.dry_run and status == "planned":
                messages.append(
                    (sys.stdout, f"Would download {relative_path} -> {destination}")
                )
        except ClientError as exc:
            code = exc.response["Error"]["Code"]
            if code in {"404", "NoSuchKey", "NotFound"}:
                counts["missing"] += 1
                messages.append((sys.stderr, f"Missing from S3: {relative_path}"))
            else:
                counts["failed"] += 1
                messages.append((sys.stderr, f"Failed {relative_path}: {exc}"))
        except (BotoCoreError, OSError) as exc:
            counts["failed"] += 1
            messages.append((sys.stderr, f"Failed {relative_path}: {exc}"))
    return counts, messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "subjects",
        nargs="*",
        metavar="SUBJECT",
        help="numeric HCP subject IDs (default: discover all subjects)",
    )
    parser.add_argument(
        "--profile",
        default="default",
        help="profile in ~/.aws/credentials (default: default)",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=DESTINATION,
        help=f"local root for diffusion and related anatomical inputs (default: {DESTINATION})",
    )
    parser.add_argument(
        "--freesurfer-only",
        action="store_true",
        help=f"download only the FreeSurfer inputs to {FREESURFER_DESTINATION}",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="number of subjects to download in parallel (default: 4)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="check object availability and print download paths without writing files",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="download again even if the local file size matches S3",
    )
    args = parser.parse_intermixed_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if any(
        not (subject.isascii() and subject.isdecimal()) for subject in args.subjects
    ):
        parser.error("subject IDs must contain only ASCII digits")

    try:
        import boto3
        from boto3.s3.transfer import TransferConfig
        from botocore.config import Config
        from botocore.credentials import SharedCredentialProvider
        from botocore.exceptions import BotoCoreError, ClientError
    except ImportError:
        parser.exit(
            1, "Boto3 is required. Install it with python3 -m pip install boto3.\n"
        )

    try:
        credentials = SharedCredentialProvider(
            str(CREDENTIALS_FILE), args.profile
        ).load()
    except (BotoCoreError, OSError) as exc:
        parser.exit(1, f"Cannot read AWS credentials from {CREDENTIALS_FILE}: {exc}\n")
    if credentials is None:
        parser.exit(
            1,
            f"No AWS access key found for profile {args.profile!r} in {CREDENTIALS_FILE}\n",
        )

    try:
        s3 = boto3.Session(
            aws_access_key_id=credentials.access_key,
            aws_secret_access_key=credentials.secret_key,
            aws_session_token=credentials.token,
        ).client(
            "s3",
            region_name=REGION,
            config=Config(
                retries={"mode": "standard"}, max_pool_connections=args.workers * 4
            ),
        )
        subjects = sorted(set(args.subjects or discover_subjects(s3)))
    except (BotoCoreError, ClientError) as exc:
        parser.exit(1, f"Cannot access s3://{BUCKET}/{PREFIX}: {exc}\n")
    if not subjects:
        parser.exit(1, f"No subject directories found under s3://{BUCKET}/{PREFIX}\n")

    print(f"Checking {len(subjects)} subject(s) in s3://{BUCKET}/{PREFIX}", flush=True)
    transfer_config = TransferConfig(max_concurrency=4)
    totals = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            pool.submit(sync_subject, s3, subject, args, transfer_config): subject
            for subject in subjects
        }
        for job in as_completed(jobs):
            counts, messages = job.result()
            totals.update(counts)
            for stream, message in messages:
                print(message, file=stream)
            if not args.dry_run:
                print(
                    f"{jobs[job]}: {counts['downloaded']} downloaded, {counts['skipped']} skipped, "
                    f"{counts['missing']} missing, {counts['failed']} failed",
                    flush=True,
                )

    print(
        f"Total: {totals['downloaded']} downloaded, {totals['skipped']} skipped, "
        f"{totals['planned']} planned, {totals['missing']} missing, {totals['failed']} failed"
    )
    return int(bool(totals["missing"] or totals["failed"]))


if __name__ == "__main__":
    sys.exit(main())