#!/usr/bin/env python3
"""Extract the shared HCP-A inputs into numeric subject folders."""

import argparse
import re
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

if __package__:
    from . import FREESURFER_FILES, SUBJECT_FILES
else:
    from __init__ import FREESURFER_FILES, SUBJECT_FILES


def extract_subject(source, destination, subject):
    match = re.fullmatch(r"HCA([0-9]+)_V[0-9]+", subject)
    if match is None:
        raise ValueError(f"Invalid subject: {subject!r}; expected HCA6000030_V1")
    numeric_id = match.group(1)
    target = destination / numeric_id
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    root = f"{subject}_MR"
    packages = {
        "DiffusionRecommended": [(p, p) for p in SUBJECT_FILES if p.startswith("T1w/Diffusion/")],
        "StructuralRecommended": [(p, p) for p in SUBJECT_FILES if not p.startswith("T1w/Diffusion/")],
        "StructuralExtended": [(f"T1w/{root}/{p}", f"T1w/{numeric_id}/{p}") for p in FREESURFER_FILES],
    }
    with ExitStack() as stack:
        entries = []
        for package, paths in packages.items():
            archive = stack.enter_context(ZipFile(source / f"{root}_{package}.zip"))
            for original, output in paths:
                member = archive.getinfo(f"{root}/{original}")
                if member.is_dir() or member.file_size == 0:
                    raise ValueError(f"Empty required file: {member.filename}")
                entries.append((archive, member, output))
        destination.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".hca-{numeric_id}-", dir=destination) as staging:
            staged_subject = Path(staging) / numeric_id
            for archive, member, output in entries:
                path = staged_subject / output
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as reader, path.open("wb") as writer:
                    shutil.copyfileobj(reader, writer)
            staged_subject.rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subjects", nargs="+", help="subject visits, e.g. HCA6000030_V1")
    parser.add_argument("--source", type=Path, default=Path("/mnt/hdd"), help="ZIP directory (default: /mnt/hdd)")
    parser.add_argument("--destination", type=Path, required=True, help="parent directory for numeric subject folders")
    args = parser.parse_args()
    for subject in args.subjects:
        try:
            target = extract_subject(args.source, args.destination, subject)
        except (OSError, ValueError, KeyError) as exc:
            parser.exit(1, f"{subject}: {exc}\n")
        print(f"Extracted {len(SUBJECT_FILES) + len(FREESURFER_FILES)} files to {target}")


if __name__ == "__main__":
    main()
