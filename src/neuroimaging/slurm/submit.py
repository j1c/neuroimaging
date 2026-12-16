"""Submit one Slurm array per selected subject group."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

from .config import (
    QSIPREP_SDC_ANAT_REFERENCE_CHOICES,
    GroupRecipe,
    ResolveError,
    fail,
    resolve_groups,
    subject_input,
)
from .state import ArrayPlan, completed_subjects


DEFAULT_TEMPLATEFLOW = Path("~/.cache/templateflow")
LOG_NAMES = {
    "qsiprep": ("qsi", "qsiprep_qsirecon"),
    "fmriprep": ("fmri", "fmriprep_xcpd"),
    "freesurfer": ("fs", "freesurfer"),
}
SKIP_FLAGS = {
    "qsiprep": ("qsiprep", "qsirecon"),
    "fmriprep": ("fmriprep", "xcpd"),
    "freesurfer": (),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Submit QSIPrep/QSIRecon, fMRIPrep/xcp_d, or FreeSurfer Slurm arrays."
    )
    parser.add_argument("pipeline", choices=LOG_NAMES)
    parser.add_argument("base_dir", type=Path, help="Dataset root.")
    parser.add_argument("ids", nargs="*", help="Explicit subject labels.")
    parser.add_argument("--subjects", type=Path, help="JSON subject list or mapping of groups to lists.")
    parser.add_argument("--config", type=Path, help="YAML or TOML recipe.")
    parser.add_argument("--groups", help="Comma-separated subset of JSON groups.")
    for stage in (*SKIP_FLAGS["qsiprep"], *SKIP_FLAGS["fmriprep"]):
        parser.add_argument(f"--skip-{stage}", action="store_true", help=f"Skip the {stage} stage.")
    parser.add_argument("--constraint", "--constraints", help="Override QSIPrep/QSIRecon Slurm constraints.")
    parser.add_argument(
        "--sdc-anat-reference", choices=QSIPREP_SDC_ANAT_REFERENCE_CHOICES,
        help="Override qsiprep.sdc_anat_reference for all selected groups (default: synb0).",
    )
    for stage in (*SKIP_FLAGS["qsiprep"], *SKIP_FLAGS["fmriprep"], "freesurfer"):
        parser.add_argument(
            f"--{stage}-sif", type=Path,
            help=f"Container image for {stage}. Overrides {stage}.sif in the recipe.",
        )
    parser.add_argument(
        "--fs-license", type=Path,
        help="Required FreeSurfer license file. Overrides freesurfer.license in the recipe.",
    )
    parser.add_argument(
        "--work-dir", type=Path,
        help="Override work.dir for all selected groups (default: BASE_DIR/work).",
    )
    parser.add_argument(
        "--keep-work-dir", action="store_true",
        help="Keep each subject's work directory across stages and runs. Overrides recipe cleanup.",
    )
    parser.add_argument(
        "--templateflow-home", type=Path, default=DEFAULT_TEMPLATEFLOW,
        help="Shared TemplateFlow cache directory (default: %(default)s).",
    )
    parser.add_argument("--mail-user", default="jaewon.chung@yale.edu", help="Slurm email recipient. Pass an empty value to disable mail.")
    return parser


def absolute(path: Path | str) -> Path:
    return Path(path).expanduser().absolute()


def require_file(path: Path | str, label: str) -> Path:
    result = absolute(path)
    if not result.is_file():
        fail(f"{label} file not found: {result}")
    return result


def require_recipe_file(
    cli_path: Path | None, recipe_path: object, flag: str, recipe_key: str,
) -> Path:
    path = cli_path if cli_path is not None else recipe_path
    if path is None or (isinstance(path, str) and not path.strip()):
        fail(f"{recipe_key} is required. Set it in the recipe or pass {flag}.")
    if not isinstance(path, (str, Path)):
        fail(f"{recipe_key} must be a file path.")
    return require_file(path, recipe_key)


def directory_bind(path: Path, *, readonly: bool = False) -> str:
    return f"{path}:{path}" + (":ro" if readonly else "")


def mem_to_mb(value: str) -> int:
    match = re.fullmatch(r"([0-9]+)([MG]?)", value)
    if match is None:
        fail(f"slurm.mem must be in MB or GB (for example, 32G), got {value!r}.")
    amount, unit = match.groups()
    return int(amount) * (1000 if unit == "G" else 1)


def positive_int(value: object, key: str) -> int:
    if not str(value).isdigit() or int(str(value)) < 1:
        fail(f"{key} must be a positive integer, got {value!r}.")
    return int(str(value))


def prepare_plan(args: argparse.Namespace, base: Path, recipe: GroupRecipe) -> ArrayPlan:
    pipeline = args.pipeline
    settings = recipe.settings.copy()
    source = subject_input(pipeline, settings)
    bids, fs_dir = base / "bids", base / "freesurfer"
    license_path = require_recipe_file(
        args.fs_license, settings.get("FS_LICENSE"), "--fs-license", "freesurfer.license",
    )
    settings.update(BIDS_DIR=str(bids), FREESURFER_DIR=str(fs_dir), FS_LICENSE=str(license_path))
    binds = [directory_bind(fs_dir)]
    if source.needs_bids:
        binds.append(directory_bind(bids, readonly=True))
    completion_name = "completed_subjects.txt"
    recipe_work_dir = settings.pop("WORK_DIR", base / "work")
    if pipeline != "freesurfer":
        work_dir = args.work_dir if args.work_dir is not None else recipe_work_dir
        if not isinstance(work_dir, (str, Path)):
            fail("work.dir must be a directory path or null.")
        work = absolute(work_dir)
        templateflow = absolute(args.templateflow_home)
        settings.update(WORK_DIR=str(work), TEMPLATEFLOW_HOME=str(templateflow))
        if args.keep_work_dir:
            settings["KEEP_WORKDIR"] = "yes"
        binds.append(directory_bind(work))
        if not source.hcp:
            prep = base / pipeline
            settings[f"{pipeline.upper()}_OUT"] = str(prep)
            binds.append(directory_bind(prep))
    if pipeline == "qsiprep":
        reference = args.sdc_anat_reference or settings["QSIPREP_SDC_ANAT_REFERENCE"]
        if reference not in QSIPREP_SDC_ANAT_REFERENCE_CHOICES:
            choices = ", ".join(QSIPREP_SDC_ANAT_REFERENCE_CHOICES)
            fail(f"qsiprep.sdc_anat_reference must be one of {choices} (got {reference!r}).")
        settings["QSIPREP_SDC_ANAT_REFERENCE"] = reference
        recon = base / "qsirecon"
        settings["QSIRECON_OUT"] = str(recon)
        binds.extend([
            directory_bind(recon),
            f"{license_path}:{license_path}:ro", f"{license_path}:/opt/freesurfer/license.txt",
            directory_bind(templateflow),
        ])
        if settings["RUN_QSIPREP"] == "yes":
            gpu = settings.get("QSIPREP_GPU")
            if gpu and gpu != "none":
                settings["SBATCH_GPUS"] = 1
        else:
            completion_name = "completed_qsirecon.txt"
        if settings["RUN_QSIRECON"] == "no":
            completion_name = "completed_qsiprep.txt"
        else:
            spec = Path(settings["QSIRECON_SPEC"])
            if spec.is_absolute():
                binds.append(directory_bind(require_file(spec, "QSIRecon spec"), readonly=True))
        settings.setdefault("DELETE_QSIPREP", settings["RUN_QSIPREP"])
        if args.constraint is not None:
            settings["SBATCH_CONSTRAINTS"] = args.constraint
    elif pipeline == "fmriprep":
        xcpd = base / "xcpd"
        settings["XCPD_OUT"] = str(xcpd)
        binds.extend([
            directory_bind(xcpd),
            f"{license_path}:/opt/freesurfer/license.txt", f"{templateflow}:/opt/templateflow",
        ])
        if settings["RUN_FMRIPREP"] == "yes" and settings.get("BIDS_FILTER_FILE"):
            filter_path = require_file(settings["BIDS_FILTER_FILE"], "BIDS filter")
            binds.append(f"{filter_path}:/bids_filter.json:ro")
        if settings["RUN_XCPD"] == "no":
            completion_name = "completed_fmriprep.txt"
    else:
        binds.append(f"{license_path}:/opt/freesurfer/license.txt:ro")
        completion_name = "completed_freesurfer.txt"

    for stage in SKIP_FLAGS[pipeline]:
        if settings[f"RUN_{stage.upper()}"] == "yes":
            key = f"{stage.upper()}_SIF"
            settings[key] = str(require_recipe_file(
                getattr(args, f"{stage}_sif"), settings.get(key), f"--{stage}-sif", f"{stage}.sif",
            ))
    if pipeline == "freesurfer" or settings.get("RUN_FREESURFER") == "yes":
        if settings["FS_MODE"] not in {"module", "apptainer"}:
            fail(f"freesurfer.mode must be 'module' or 'apptainer', got {settings['FS_MODE']!r}.")
        if settings["FS_MODE"] == "apptainer":
            settings["FS_SIF"] = str(require_recipe_file(
                args.freesurfer_sif, settings.get("FS_SIF"), "--freesurfer-sif", "freesurfer.sif",
            ))

    settings["BINDS"] = ",".join(binds)
    settings["CPUS"] = positive_int(settings["CPUS"], "slurm.cpus")
    settings["MEM_MB"] = mem_to_mb(str(settings["MEM"]))
    concurrency = settings.get("MAX_CONCURRENT") or (32 if settings["PARTITION"] == "day" else 96)
    settings["MAX_CONCURRENT"] = positive_int(concurrency, "slurm.max_concurrent")
    log_prefix, _ = LOG_NAMES[pipeline]
    log_dir = base / "logs" / (f"{log_prefix}-{recipe.site}" if recipe.site else log_prefix)
    return ArrayPlan(pipeline, recipe.name, recipe.site, recipe.subjects, str(log_dir / completion_name), settings)


def submit_plan(plan: ArrayPlan, mail_user: str) -> bool:
    cfg = plan.settings
    completed_log = Path(plan.completed_log)
    log_dir = completed_log.parent
    log_dir.mkdir(parents=True, exist_ok=True)
    finished = completed_subjects(completed_log)
    pending = [subject for subject in plan.subjects if subject not in finished]
    print(f"Group {plan.group}:")
    print(f"  {len(plan.subjects) - len(pending)} already completed, {len(pending)} pending.")
    if not pending:
        return False

    for key in (
        "TEMPLATEFLOW_HOME", "FREESURFER_DIR", "WORK_DIR",
        "QSIPREP_OUT", "QSIRECON_OUT", "FMRIPREP_OUT", "XCPD_OUT",
    ):
        if key in cfg:
            Path(cfg[key]).mkdir(parents=True, exist_ok=True)

    interpreter = os.path.abspath(sys.executable)
    if any(character.isspace() for character in interpreter):
        fail(f"Slurm's Python shebang requires an interpreter path without whitespace: {interpreter}")
    plan.subjects = pending
    plan_path = plan.write()
    _, prefix = LOG_NAMES[plan.pipeline]
    job_name = f"{prefix}_array"
    if plan.site:
        job_name += f"_{plan.site}"
    # Slurm spools this small Python script. The array plan and environment
    # stay on the shared filesystem for delayed starts and requeues.
    script = (
        f"#!{interpreter} -u\n"
        "from neuroimaging.slurm.worker import main\n"
        f"raise SystemExit(main({str(plan_path)!r}))\n"
    )
    command = [
        "sbatch", f"--job-name={job_name}", f"--partition={cfg['PARTITION']}",
        f"--cpus-per-task={cfg['CPUS']}", f"--mem={cfg['MEM']}", f"--time={cfg['TIME']}",
        f"--array=0-{len(pending) - 1}%{cfg['MAX_CONCURRENT']}",
        f"--output={log_dir / (prefix + '_%A_%a.out')}", "--export=ALL", "--requeue",
    ]
    if mail_user:
        command.extend([f"--mail-user={mail_user}", "--mail-type=END,FAIL"])
    if cfg.get("SBATCH_GPUS"):
        command.append(f"--gpus={cfg['SBATCH_GPUS']}")
    if cfg.get("SBATCH_CONSTRAINTS"):
        command.append(f"--constraint={cfg['SBATCH_CONSTRAINTS']}")

    print(f"  Array plan: {plan_path}", flush=True)
    result = subprocess.run(command, input=script, text=True, stdout=subprocess.PIPE, check=True)
    print(result.stdout.strip())
    print(f"  Logs: {log_dir / (prefix + '_%A_%a.out')}")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_intermixed_args(argv)
    try:
        base = args.base_dir.expanduser().resolve(strict=True)
        if not base.is_dir():
            fail(f"Dataset root is not a directory: {base}")
        if args.subjects and args.ids:
            fail("Pass either --subjects or positional subject IDs.")
        if args.groups and not args.subjects:
            fail("--groups requires --subjects.")
        if args.constraint is not None and args.pipeline != "qsiprep":
            fail("--constraint applies to the qsiprep pipeline.")
        if args.sdc_anat_reference is not None and args.pipeline != "qsiprep":
            fail("--sdc-anat-reference applies to the qsiprep pipeline.")
        if args.keep_work_dir and args.pipeline == "freesurfer":
            fail("--keep-work-dir applies only to the qsiprep and fmriprep pipelines.")
        selected = {
            stage for stages in SKIP_FLAGS.values() for stage in stages
            if getattr(args, f"skip_{stage}")
        }
        if selected - set(SKIP_FLAGS[args.pipeline]):
            fail(f"Skip flags for {', '.join(sorted(selected))} do not apply to {args.pipeline}.")
        recipes = resolve_groups(
            args.pipeline, base, subjects_path=args.subjects, config_path=args.config,
            ids=args.ids, group_filter=args.groups, skip={f"RUN_{stage.upper()}" for stage in selected},
        )
        plans = [prepare_plan(args, base, recipe) for recipe in recipes]
        if not sum(submit_plan(plan, args.mail_user) for plan in plans):
            print("No arrays submitted.")
    except (ResolveError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
