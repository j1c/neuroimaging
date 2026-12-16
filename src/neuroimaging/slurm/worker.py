"""Execute one subject from a Slurm array plan."""

import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from time import monotonic

from .config import ResolveError, bare_subject, subject_input
from .state import ArrayPlan, record_completed


LICENSE_IN_CONTAINER = "/opt/freesurfer/license.txt"
MULTISHELL_SPEC = "mrtrix_multishell_msmt_ACT-hsvs"
SINGLESHELL_SPEC = "mrtrix_singleshell_ss3t_ACT-hsvs"


class Task:
    def __init__(self, plan: ArrayPlan, index: int):
        self.plan = plan
        self.cfg = plan.settings
        self.source = subject_input(plan.pipeline, self.cfg)
        self.index = index
        self.subject = bare_subject(plan.subjects[index])
        self.source.validate_subject(self.subject)
        self.label = f"sub-{self.subject}"
        self.runtimes: dict[str, timedelta | None] = {}

    def path(self, key: str) -> Path:
        return Path(self.cfg[key])

    def enabled(self, key: str) -> bool:
        return self.cfg.get(key) == "yes"

    @property
    def downstream_input_key(self) -> str:
        return "BIDS_DIR" if self.source.hcp else f"{self.plan.pipeline.upper()}_OUT"

    def container(self, image: str, *flags: str) -> list[str]:
        return ["apptainer", "run", "--cleanenv", *flags, "--bind", self.cfg["BINDS"], self.cfg[image]]

    def participant(self, input_dir: str, output_dir: str) -> list[str]:
        return [self.cfg[input_dir], self.cfg[output_dir], "participant", "--participant-label", self.subject]

    def resources(self, threads: int | None = None) -> list[str]:
        cpus = str(self.cfg["CPUS"] if threads is None else threads)
        return ["--nprocs", cpus, "--omp-nthreads", cpus, "--mem-mb", str(self.cfg["MEM_MB"])]

    def complete(self) -> None:
        record_completed(Path(self.plan.completed_log), self.subject)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        job_id = os.environ.get("SLURM_ARRAY_JOB_ID", "unknown")
        print(f"\n{name} — {self.label}, array {job_id}[{self.index}] ({datetime.now().astimezone():%F %T %Z})", flush=True)
        started = monotonic()
        try:
            yield
        finally:
            self.runtimes[name] = timedelta(seconds=monotonic() - started)


def run_command(command: list[str]) -> int:
    print("Command:", shlex.join(command), flush=True)
    started = monotonic()
    result = subprocess.run(command, check=False)
    status = result.returncode
    if status < 0:
        status = 128 - status
    print(f"{command[0]} exited {status} after {monotonic() - started:.1f}s.", flush=True)
    return status


def remove_path(path: Path) -> None:
    if not (path.exists() or path.is_symlink()):
        return
    print(f"Removing {path}")
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def remove_report_and_derivatives(task: Task, output: str) -> None:
    root = task.path(output)
    remove_path(root / task.label)
    remove_path(root / f"{task.label}.html")


def existing_input(task: Task, pipeline: str) -> None:
    path = task.path(task.downstream_input_key) / (task.subject if task.source.hcp else task.label)
    if not path.is_dir():
        raise ResolveError(f"Cannot skip {pipeline}. {task.source.label} missing: {path}")
    print(f"Skipping {pipeline}. Using {task.source.label} at {path}")


def prepare_work_directory(task: Task, work: Path) -> None:
    if work.is_dir():
        if task.enabled("CLEAN_WORKDIR") and not task.enabled("KEEP_WORKDIR"):
            with task.stage("Clean work directory"):
                remove_path(work)
        else:
            print(f"Keeping work directory: {work}")


def clean_work_after_success(task: Task, work: Path) -> None:
    if task.enabled("KEEP_WORKDIR"):
        print(f"Keeping work directory: {work}")
    else:
        remove_path(work)


def run_qsiprep(task: Task, work: Path) -> int:
    cfg = task.cfg
    # Jobs queued before this option was configurable used "none".
    reference = cfg.get("QSIPREP_SDC_ANAT_REFERENCE", "none")
    gpu = cfg.get("QSIPREP_GPU", "")
    container_flags = []
    if gpu and gpu != "none":
        container_flags.append("--nv")
        cuda_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cuda_devices:
            container_flags.extend(["--env", f"CUDA_VISIBLE_DEVICES={cuda_devices}"])
        if shutil.which("nvidia-smi"):
            run_command(["nvidia-smi"])
        else:
            print("WARNING: nvidia-smi not found on this node.")
    container_flags.extend(["--env", f"TEMPLATEFLOW_HOME={cfg['TEMPLATEFLOW_HOME']}"])
    command = [
        *task.container("QSIPREP_SIF", *container_flags),
        *task.participant("BIDS_DIR", "QSIPREP_OUT"),
        "--denoise-method", cfg["QSIPREP_DENOISE"],
        "--unringing-method", cfg["QSIPREP_UNRING"],
        *task.resources(),
        "--stop-on-first-crash", "--notrack", "--skip-bids-validation", "-v",
        "--work-dir", str(work),
        "--output-spaces", *cfg["QSIPREP_OUTPUT_SPACES"].split(),
        "--sdc-anat-reference", reference,
    ]
    fieldmapless_method = {"invt1w": "syn", "t2w": "unpile"}.get(reference)
    if fieldmapless_method:
        command.extend(["--sdc-fieldmapless-method", fieldmapless_method])
    for option, key in (("--ignore", "QSIPREP_IGNORE"), ("--gpu", "QSIPREP_GPU")):
        if cfg.get(key):
            command.extend([option, *cfg[key].split()])
    return run_command(command)


def run_qsirecon(task: Task, work: Path) -> int:
    cfg = task.cfg
    return run_command([
        *task.container("QSIRECON_SIF", "--contain", "--env", f"TEMPLATEFLOW_HOME={cfg['TEMPLATEFLOW_HOME']}"),
        *task.participant(task.downstream_input_key, "QSIRECON_OUT"),
        *task.resources(),
        "--fs-license-file", cfg["FS_LICENSE"],
        "--fs-subjects-dir", cfg["FREESURFER_DIR"],
        "--input-type", cfg["QSIRECON_INPUT_TYPE"],
        "--recon-spec", cfg["QSIRECON_SPEC"],
        "--atlases", *cfg["QSIRECON_ATLAS"].split(),
        "--stop-on-first-crash", "--notrack", "-v", "--work-dir", str(work),
    ])


def teardown_qsirecon(task: Task) -> int:
    spec = task.cfg["QSIRECON_SPEC"]
    directory = "qsirecon-MRtrix3_act-HSVS"
    if spec == SINGLESHELL_SPEC:
        directory = "qsirecon-MRtrix3_fork-SS3T_act-HSVS"
    elif spec != MULTISHELL_SPEC:
        print(f"WARNING: Unrecognized QSIRecon spec {spec!r}. Checking {directory}.")
    output = task.path("QSIRECON_OUT") / "derivatives" / directory / task.label
    if not output.is_dir():
        print(f"WARNING: QSIRecon subject output not found. Keeping QSIPrep derivatives: {output}")
        return 1

    deleted = 0
    for root, _, names in os.walk(output):
        for name in names:
            if name.endswith((".tck.gz", "exemplarbundles.zip")):
                path = Path(root) / name
                if not path.is_symlink() and path.is_file():
                    path.unlink()
                    deleted += 1
    print(f"Removed {deleted} tractography or exemplar files from {output}")
    if task.enabled("DELETE_QSIPREP") and not task.source.hcp:
        remove_report_and_derivatives(task, "QSIPREP_OUT")
    return 0


def run_diffusion(task: Task) -> int:
    work = task.path("WORK_DIR") / task.label
    if not task.enabled("RUN_QSIPREP"):
        task.runtimes["QSIPrep"] = None
        existing_input(task, "QSIPrep")
    prepare_work_directory(task, work)
    if task.enabled("RUN_QSIPREP"):
        with task.stage("QSIPrep"):
            if status := run_qsiprep(task, work):
                return status
            clean_work_after_success(task, work)
    if not task.enabled("RUN_QSIRECON"):
        task.runtimes["QSIRecon"] = None
        task.complete()
        return 0

    with task.stage("QSIRecon"):
        if status := run_qsirecon(task, work):
            return status
    with task.stage("Teardown"):
        if status := teardown_qsirecon(task):
            return status
        clean_work_after_success(task, work)
        task.complete()
    return 0


def t1w_input(subject_dir: Path) -> tuple[Path, str]:
    anat = subject_dir / "anat"
    if not anat.is_dir():
        sessions = sorted(path for path in subject_dir.glob("ses-*/anat") if path.is_dir())
        if not sessions:
            raise ResolveError(f"No anatomical directory under {subject_dir}.")
        anat = sessions[0]
    images = sorted(
        path for path in anat.iterdir()
        if not path.is_symlink() and path.is_file()
        and path.name.endswith(("_T1w.nii", "_T1w.nii.gz"))
    )
    if not images:
        raise ResolveError(f"No T1w file found in {anat}.")
    if len(images) > 1:
        print(f"Found {len(images)} T1w files. Using the first in lexicographic order.")
    session = anat.parent.name if anat.parent.name.startswith("ses-") else ""
    return images[0], session


def load_module(name: str) -> None:
    # Both Lmod and Environment Modules emit Python to apply a trusted
    # site module's environment changes to this worker process.
    backend = os.environ.get("LMOD_CMD") or os.environ.get("MODULES_CMD") or shutil.which("modulecmd")
    if not backend:
        raise ResolveError("No Lmod or Environment Modules backend is available for freesurfer.mode=module.")
    result = subprocess.run(
        [backend, "python", "load", name], text=True, stdout=subprocess.PIPE, check=True,
    )
    namespace = {"os": os, "sys": sys}
    exec(compile(result.stdout, f"{backend} python load", "exec"), namespace)
    if namespace.get("_mlstatus") is False:
        raise ResolveError(f"Failed to load FreeSurfer module {name!r}.")


def link_session_alias(fs_dir: Path, subject: str, session: str) -> None:
    alias = fs_dir / f"{subject}_{session}"
    if alias.is_symlink():
        if os.readlink(alias) == subject:
            return
        alias.unlink()
    elif alias.exists():
        raise ResolveError(f"Session alias would replace an existing file or directory: {alias}")
    alias.symlink_to(subject, target_is_directory=True)


def run_freesurfer(task: Task, *, standalone: bool) -> int:
    cfg = task.cfg
    image, session = t1w_input(task.path("BIDS_DIR") / task.label)
    print(f"FreeSurfer recon-all ({cfg['FS_MODE']}), T1w file: {image}")
    fs_dir = task.path("FREESURFER_DIR")
    command = [
        "recon-all", "-subject", task.label, "-i", str(image), "-all",
        "-threads", str(cfg["CPUS"]), "-sd", str(fs_dir),
    ]
    if cfg["FS_MODE"] == "module":
        os.environ["FS_LICENSE"] = cfg["FS_LICENSE"]
        load_module(cfg["FS_MODULE"])
        if not shutil.which("recon-all"):
            raise ResolveError(f"recon-all not found after loading {cfg['FS_MODULE']!r}.")
    else:
        flags = ["--env", f"FS_LICENSE={LICENSE_IN_CONTAINER}"] if standalone else []
        command = task.container("FS_SIF", *flags) + command
    prior = fs_dir / task.label
    if prior.is_dir():
        remove_path(prior)
    status = run_command(command)
    if status == 0 and standalone:
        if session:
            link_session_alias(fs_dir, task.label, session)
        task.complete()
    return status


def run_fmriprep(task: Task, work: Path) -> int:
    cfg = task.cfg
    command = [
        *task.container("FMRIPREP_SIF", "--env", "TEMPLATEFLOW_HOME=/opt/templateflow"),
        *task.participant("BIDS_DIR", "FMRIPREP_OUT"),
        "--fs-license-file", LICENSE_IN_CONTAINER,
        "--fs-subjects-dir", cfg["FREESURFER_DIR"], "--fs-no-resume",
        "--output-spaces", *cfg["FMRIPREP_SPACES"].split(),
        *task.resources(),
        "--stop-on-first-crash", "--notrack", "--skip-bids-validation", "-v", "--work-dir", str(work),
    ]
    if cfg.get("BIDS_FILTER_FILE"):
        command.extend(["--bids-filter-file", "/bids_filter.json"])
    return run_command(command)


def run_xcpd(task: Task, work: Path) -> int:
    cfg = task.cfg
    command = [
        *task.container("XCPD_SIF", "--containall", "--env", "TEMPLATEFLOW_HOME=/opt/templateflow"),
        *task.participant(task.downstream_input_key, "XCPD_OUT"),
        "--fs-license-file", LICENSE_IN_CONTAINER, "--mode", "linc",
        "--input-type", cfg["XCPD_INPUT_TYPE"], "--skip", *cfg["XCPD_SKIP"].split(),
        "--file-format", "nifti", "--nuisance-regressors", "36P", "--smoothing", "0",
        "--atlases", *cfg["XCPD_ATLAS"].split(), "--disable-bandpass-filter",
        "--report-output-level", "subject", *task.resources(threads=1),
        "--notrack", "-vv", "--work-dir", str(work),
    ]
    if cfg.get("XCPD_DESPIKE"):
        command.extend(["--despike", cfg["XCPD_DESPIKE"]])
    return run_command(command)


def remove_func_niftis(output: Path) -> None:
    if not output.is_dir():
        print(f"WARNING: xcp_d subject output not found: {output}")
        return
    deleted = 0
    for root_str, _, names in os.walk(output):
        root = Path(root_str)
        if "func" in root.relative_to(output).parts:
            for name in names:
                path = root / name
                if name.endswith(".nii.gz") and not path.is_symlink() and path.is_file():
                    path.unlink()
                    deleted += 1
    print(f"Removed {deleted} NIfTI files under func/ in {output}")


def run_functional(task: Task) -> int:
    prep = task.enabled("RUN_FMRIPREP")
    delete_prep_on_failure = prep and task.enabled("DELETE_FMRIPREP_ON_FAILURE")
    work = task.path("WORK_DIR") / task.label
    if not prep:
        task.runtimes["fMRIPrep"] = None
        existing_input(task, "fMRIPrep")
    if task.enabled("RUN_FREESURFER"):
        with task.stage("FreeSurfer"):
            if status := run_freesurfer(task, standalone=False):
                return status
    else:
        task.runtimes["FreeSurfer"] = None

    prepare_work_directory(task, work)
    if prep:
        with task.stage("fMRIPrep"):
            status = run_fmriprep(task, work)
            if status == 0:
                clean_work_after_success(task, work)
        if status:
            if delete_prep_on_failure:
                with task.stage("Teardown"):
                    remove_report_and_derivatives(task, "FMRIPREP_OUT")
            return status

    if not task.enabled("RUN_XCPD"):
        task.runtimes["xcp_d"] = None
        task.complete()
        return 0

    with task.stage("xcp_d"):
        status = run_xcpd(task, work)
    with task.stage("Teardown"):
        if status:
            if task.enabled("DELETE_XCPD_ON_FAILURE"):
                remove_report_and_derivatives(task, "XCPD_OUT")
            if delete_prep_on_failure:
                remove_report_and_derivatives(task, "FMRIPREP_OUT")
            return 1
        if task.enabled("DELETE_XCPD_FUNC_NIFTI"):
            remove_func_niftis(task.path("XCPD_OUT") / task.label)
        if prep:
            remove_path(task.path("FMRIPREP_OUT") / task.label)
        clean_work_after_success(task, work)
        task.complete()
    return 0


def main(plan_path: str | Path) -> int:
    started = monotonic()
    task = None
    try:
        plan = ArrayPlan.read(Path(plan_path))
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])
        if not 0 <= index < len(plan.subjects):
            raise ResolveError(f"Array task index {index} is out of range for {plan_path}.")
        task = Task(plan, index)
        node = os.environ.get("SLURMD_NODENAME", platform.node())
        print(f"Starting {plan.pipeline} for {task.label} (group {plan.group}, node {node}).", flush=True)

        if plan.pipeline == "qsiprep":
            status = run_diffusion(task)
        elif plan.pipeline == "fmriprep":
            status = run_functional(task)
        elif plan.pipeline == "freesurfer":
            with task.stage("FreeSurfer"):
                status = run_freesurfer(task, standalone=True)
        else:
            raise ResolveError(f"Unknown pipeline: {plan.pipeline!r}")
        print(f"Finished {plan.pipeline} for {task.label} with exit code {status}.", flush=True)
        return status
    except (ResolveError, OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        total = timedelta(seconds=monotonic() - started)
        if task is not None:
            print("\nRuntime summary")
            for name, elapsed in task.runtimes.items():
                print(f"  {name}: {elapsed if elapsed is not None else 'skipped'}")
        print(f"Total runtime: {total}", flush=True)
