"""Load subject selections and merge pipeline recipes."""

from __future__ import annotations

import json
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterable, Mapping
from typing import Any, NoReturn

IMPLICIT_GROUP = "default"

PIPELINE_DEFAULTS: dict[str, dict[str, Any]] = {
    "qsiprep": {
        "PARTITION": "scavenge",
        "CPUS": 8,
        "MEM": "16G",
        "TIME": "8:00:00",
        "MAX_CONCURRENT": 96,
        "QSIPREP_OUTPUT_SPACES": "acpc:res-nativemin",
        "QSIPREP_SDC": "eddy",
        "QSIPREP_SDC_ANAT_REFERENCE": "synb0",
        "QSIPREP_DENOISE": "dwidenoise",
        "QSIPREP_UNRING": "mrdegibbs",
        "QSIRECON_SPEC": "mrtrix_singleshell_ss3t_ACT-hsvs",
        "QSIRECON_INPUT_TYPE": "qsiprep",
        "QSIRECON_ATLAS": "4S156Parcels 4S256Parcels 4S456Parcels 4S556Parcels 4S656Parcels Gordon333Ext",
        "RUN_QSIPREP": "yes",
        "RUN_QSIRECON": "yes",
        "CLEAN_WORKDIR": "yes",
        "KEEP_WORKDIR": "no",
    },
    "fmriprep": {
        "PARTITION": "scavenge",
        "CPUS": 8,
        "MEM": "16G",
        "TIME": "3:00:00",
        "FMRIPREP_SPACES": "MNI152NLin2009cAsym:res-2",
        "XCPD_INPUT_TYPE": "fmriprep",
        "XCPD_ATLAS": "4S156Parcels 4S256Parcels 4S456Parcels 4S556Parcels 4S656Parcels Gordon",
        "XCPD_SKIP": "alff reho",
        "RUN_FMRIPREP": "yes",
        "RUN_XCPD": "yes",
        "RUN_FREESURFER": "no",
        "CLEAN_WORKDIR": "yes",
        "KEEP_WORKDIR": "no",
        "DELETE_FMRIPREP_ON_FAILURE": "no",
        "DELETE_XCPD_ON_FAILURE": "no",
        "DELETE_XCPD_FUNC_NIFTI": "no",
        "FS_MODE": "module",
        "FS_MODULE": "FreeSurfer/8.0.0-centos8_x86_64",
    },
    "freesurfer": {
        "PARTITION": "day",
        "CPUS": 8,
        "MEM": "32G",
        "TIME": "2:30:00",
        "MAX_CONCURRENT": 96,
        "FS_MODE": "module",
        "FS_MODULE": "FreeSurfer/8.0.0-centos8_x86_64",
    },
}

SLURM_KEYS = {
    "constraints": "SBATCH_CONSTRAINTS",
    "partition": "PARTITION",
    "cpus": "CPUS",
    "mem": "MEM",
    "time": "TIME",
    "max_concurrent": "MAX_CONCURRENT",
}

MOVED_QSIPREP_KEYS = {
    "recon_spec": "qsirecon.recon_spec",
    "input_type": "qsirecon.input_type",
    "atlas": "qsirecon.atlas",
    "recon_sif": "qsirecon.sif",
}

QSIPREP_SDC_ANAT_REFERENCE_CHOICES = ("none", "synb0", "invt1w", "t2w")

QSIPREP_IGNORE_CHOICES = (
    "fieldmaps",
    "pepolar-dwis",
    "t2w",
    "phase",
    "sdc",
    "shims",
    "fov",
    "gradwarp",
    "jacobian",
)

QSIPREP_GPU_CHOICES = (
    "diffprep",
    "drbuddi",
    "eddy",
    "synthseg",
    "synthstrip",
    "all",
    "none",
)

SECTION_KEYS = {
    "qsiprep": {
        "run": "RUN_QSIPREP",
        "output_spaces": "QSIPREP_OUTPUT_SPACES",
        "sdc": "QSIPREP_SDC",
        "sdc_anat_reference": "QSIPREP_SDC_ANAT_REFERENCE",
        "denoise": "QSIPREP_DENOISE",
        "unring": "QSIPREP_UNRING",
        "ignore": "QSIPREP_IGNORE",
        "gpu": "QSIPREP_GPU",
        "sif": "QSIPREP_SIF",
    },
    "qsirecon": {
        "run": "RUN_QSIRECON",
        "recon_spec": "QSIRECON_SPEC",
        "input_type": "QSIRECON_INPUT_TYPE",
        "atlas": "QSIRECON_ATLAS",
        "sif": "QSIRECON_SIF",
        "delete_qsiprep": "DELETE_QSIPREP",
    },
    "fmriprep": {
        "spaces": "FMRIPREP_SPACES",
        "run": "RUN_FMRIPREP",
        "run_freesurfer": "RUN_FREESURFER",
        "delete_on_failure": "DELETE_FMRIPREP_ON_FAILURE",
        "bids_filter_file": "BIDS_FILTER_FILE",
        "sif": "FMRIPREP_SIF",
    },
    "xcpd": {
        "run": "RUN_XCPD",
        "input_type": "XCPD_INPUT_TYPE",
        "skip": "XCPD_SKIP",
        "atlas": "XCPD_ATLAS",
        "sif": "XCPD_SIF",
        "despike": "XCPD_DESPIKE",
        "delete_on_failure": "DELETE_XCPD_ON_FAILURE",
        "delete_func_niftis": "DELETE_XCPD_FUNC_NIFTI",
    },
    "freesurfer": {
        "mode": "FS_MODE",
        "module": "FS_MODULE",
        "sif": "FS_SIF",
        "license": "FS_LICENSE",
    },
    "work": {
        "dir": "WORK_DIR",
        "clean": "CLEAN_WORKDIR",
        "keep": "KEEP_WORKDIR",
    },
}

YES_NO_KEYS = {
    "CLEAN_WORKDIR": "work.clean",
    "KEEP_WORKDIR": "work.keep",
    "DELETE_QSIPREP": "qsirecon.delete_qsiprep",
    "RUN_FREESURFER": "fmriprep.run_freesurfer",
    "RUN_XCPD": "xcpd.run",
    "DELETE_FMRIPREP_ON_FAILURE": "fmriprep.delete_on_failure",
    "DELETE_XCPD_ON_FAILURE": "xcpd.delete_on_failure",
    "DELETE_XCPD_FUNC_NIFTI": "xcpd.delete_func_niftis",
}


class ResolveError(Exception):
    pass


def fail(message: str) -> NoReturn:
    raise ResolveError(message)


def bare_subject(label: Any) -> str:
    text = str(label).strip()
    if text.startswith("sub-"):
        text = text[4:]
    if not text:
        fail("Empty subject label in subject list.")
    if "/" in text or "\\" in text or any(ord(char) < 32 for char in text):
        fail(f"Invalid subject label: {text!r}")
    return text


def validate_group_name(name: str) -> None:
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        fail(f"Invalid group name: {name!r}")
    if "\t" in name or "\n" in name:
        fail(f"Invalid group name (contains whitespace control chars): {name!r}")


def deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    raw = path.read_bytes()
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError:
            fail("PyYAML is required to read YAML configs (pip install pyyaml).")
        try:
            data = yaml.safe_load(raw.decode("utf-8"))
        except yaml.YAMLError as exc:
            fail(f"Invalid YAML config ({path}): {exc}")
    elif suffix == ".toml":
        try:
            data = tomllib.loads(raw.decode("utf-8"))
        except tomllib.TOMLDecodeError as exc:
            fail(f"Invalid TOML config ({path}): {exc}")
    else:
        fail(f"Unsupported config format: {path} (use .yaml, .yml, or .toml)")
    if data is None:
        data = {}
    if not isinstance(data, dict):
        fail(f"Config root must be a mapping: {path}")
    return data


def load_subject_groups(
    subjects_path: Path | None,
    ids: Iterable[str] | None,
) -> tuple[bool, dict[str, list[str]]]:
    id_list = [bare_subject(s) for s in (ids or []) if str(s).strip()]
    if id_list and subjects_path:
        fail("Pass either --subjects or --ids, not both.")

    if id_list:
        return False, {IMPLICIT_GROUP: id_list}

    if subjects_path is not None:
        try:
            data = json.loads(subjects_path.read_text())
        except json.JSONDecodeError as exc:
            fail(f"Invalid subject JSON ({subjects_path}): {exc}")
        if isinstance(data, list):
            subjects = [bare_subject(s) for s in data]
            if not subjects:
                fail(f"Subject JSON list is empty: {subjects_path}")
            return False, {IMPLICIT_GROUP: subjects}
        if isinstance(data, dict):
            groups: dict[str, list[str]] = {}
            for key, value in data.items():
                validate_group_name(str(key))
                if not isinstance(value, list):
                    fail(
                        f"Subject JSON key {key!r} must map to a list of subjects, "
                        f"got {type(value).__name__}."
                    )
                groups[str(key)] = [bare_subject(s) for s in value]
            if not groups:
                fail(f"Subject JSON object has no keys: {subjects_path}")
            return True, groups
        fail(
            f"Subject JSON must be a list or an object of lists, "
            f"got {type(data).__name__}: {subjects_path}"
        )

    return False, {}


def is_hcp_subject(name: str) -> bool:
    # Native HCP inputs use the folder name verbatim, including AABC visit IDs.
    # A shared bids/ root can also contain BIDS subjects and dataset-level folders.
    return not name.startswith((".", "sub-")) and name not in {
        "code", "derivatives", "logs", "phenotype", "sourcedata", "stimuli",
    }


@dataclass(frozen=True)
class SubjectInput:
    folder: str
    label: str
    hcp: bool = False
    needs_bids: bool = False

    def validate_subject(self, subject: str) -> None:
        if self.hcp and not is_hcp_subject(subject):
            fail(f"Invalid HCP subject folder name: {subject!r}.")


def subject_input(pipeline: str, settings: Mapping[str, Any]) -> SubjectInput:
    if pipeline == "qsiprep" and settings["RUN_QSIPREP"] == "no":
        if settings["QSIRECON_INPUT_TYPE"] == "hcpya":
            return SubjectInput("bids", "HCP-YA input", hcp=True, needs_bids=True)
        return SubjectInput("qsiprep", "QSIPrep derivatives")
    if pipeline == "fmriprep" and settings["RUN_FMRIPREP"] == "no":
        if settings["XCPD_INPUT_TYPE"] == "hcp":
            return SubjectInput("bids", "HCP input", hcp=True, needs_bids=True)
        run_freesurfer = settings["RUN_FREESURFER"] == "yes"
        return SubjectInput("fmriprep", "fMRIPrep derivatives", needs_bids=run_freesurfer)
    return SubjectInput("bids", "BIDS", needs_bids=True)


def discover_subjects(input_dir: Path, *, hcp: bool = False) -> list[str]:
    subjects = []
    for entry in sorted(input_dir.iterdir()):
        matches = is_hcp_subject(entry.name) if hcp else entry.name.startswith("sub-")
        if matches and entry.is_dir():
            subjects.append(bare_subject(entry.name))
    if not subjects:
        expected = "HCP subject directories without a sub- prefix" if hcp else "sub-* directories"
        fail(f"No subjects found in {input_dir}. Expected {expected}.")
    return subjects


def normalize_yes_no(value: Any, key: str) -> str:
    """Map a config flag to 'yes' or 'no'.

    Unquoted YAML ``yes``/``no`` load as booleans under PyYAML, so both forms
    are accepted.
    """
    if isinstance(value, bool):
        return "yes" if value else "no"
    text = str(value).strip().lower()
    if text in {"y", "yes", "true", "1"}:
        return "yes"
    if text in {"n", "no", "false", "0"}:
        return "no"
    fail(f"{key} must be 'yes' or 'no' (got {value!r}).")


def normalize_choices(value: Any, key: str, allowed: tuple[str, ...]) -> str:
    """Normalize an optional list or a space- or comma-separated string."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        fail(f"{key} must be a list or a space-delimited string (got {value!r}).")
    choices = list(
        dict.fromkeys(
            token.lower()
            for item in value
            if item is not None
            for token in str(item).replace(",", " ").split()
        )
    )
    unknown = [choice for choice in choices if choice not in allowed]
    if unknown:
        fail(
            f"{key} has unknown choice(s): {', '.join(unknown)}. Allowed: {', '.join(allowed)}."
        )
    return " ".join(choices)


def normalize_despike(value: Any) -> str:
    """Map a config despike value to xcp_d's y/n choice.

    Unquoted YAML ``y``/``n`` load as booleans under PyYAML, so both forms
    are accepted. Omit the key entirely to leave xcp_d at its mode default.
    """
    if isinstance(value, bool):
        return "y" if value else "n"
    text = str(value).strip().lower()
    if text in {"y", "yes"}:
        return "y"
    if text in {"n", "no"}:
        return "n"
    fail(
        "xcpd.despike must be 'y' or 'n' "
        f"(got {value!r}). Omit the key to leave despiking at xcp_d's default."
    )


def recipe_settings(recipe: Mapping[str, Any]) -> dict[str, Any]:
    # Set a default for recipes that omit Slurm constraints.
    env: dict[str, Any] = {"SBATCH_CONSTRAINTS": ""}
    slurm = recipe.get("slurm") or {}
    if slurm and not isinstance(slurm, dict):
        fail("'slurm' must be a mapping.")
    if isinstance(slurm, dict):
        for src, dest in SLURM_KEYS.items():
            if src in slurm and slurm[src] is not None:
                env[dest] = slurm[src]

    qsiprep = recipe.get("qsiprep") or {}
    if isinstance(qsiprep, dict):
        if qsiprep.get("output_res") is not None:
            if qsiprep.get("output_spaces") is not None:
                fail(
                    "Set qsiprep.output_spaces or deprecated qsiprep.output_res, not both."
                )
            value = qsiprep["output_res"]
            try:
                resolution = float(value)
                if not 0 < resolution < float("inf"):
                    raise ValueError
            except (TypeError, ValueError):
                fail(
                    f"qsiprep.output_res must be a positive resolution in mm (got {value!r})."
                )
            token = format(resolution, ".15g").replace(".", "p")
            env["QSIPREP_OUTPUT_SPACES"] = f"acpc:res-{token}mm"
            print(
                "WARNING: qsiprep.output_res is deprecated; use "
                f"qsiprep.output_spaces: acpc:res-{token}mm instead.",
                file=sys.stderr,
            )
        leftover = [
            key
            for key in MOVED_QSIPREP_KEYS
            if key in qsiprep and qsiprep[key] is not None
        ]
        if leftover:
            hints = ", ".join(
                f"qsiprep.{key} -> {MOVED_QSIPREP_KEYS[key]}" for key in leftover
            )
            fail("QSIRecon keys must live under 'qsirecon', not 'qsiprep': " + hints)
        if "cuda" in qsiprep and qsiprep["cuda"] is not None:
            fail(
                "qsiprep.cuda has been replaced by qsiprep.gpu "
                "(choices: " + ", ".join(QSIPREP_GPU_CHOICES) + ")."
            )

    for section, mapping in SECTION_KEYS.items():
        block = recipe.get(section) or {}
        if block and not isinstance(block, dict):
            fail(f"{section!r} must be a mapping.")
        if not isinstance(block, dict):
            continue
        for src, dest in mapping.items():
            if src not in block or block[src] is None:
                continue
            value = block[src]
            if dest in {"BIDS_FILTER_FILE", "WORK_DIR"} and str(value).strip() in {
                "",
                "none",
                "None",
                "null",
            }:
                continue
            if dest == "XCPD_DESPIKE":
                env[dest] = normalize_despike(value)
                continue
            if dest == "QSIPREP_OUTPUT_SPACES":
                if isinstance(value, str):
                    spaces = value.split()
                elif isinstance(value, (list, tuple)) and all(
                    isinstance(item, str) for item in value
                ):
                    spaces = [token for item in value for token in item.split()]
                else:
                    fail(
                        "qsiprep.output_spaces must be a list of strings or a space-delimited string."
                    )
                if not spaces:
                    fail("qsiprep.output_spaces must contain at least one space.")
                env[dest] = " ".join(spaces)
                continue
            if dest == "QSIPREP_IGNORE":
                env[dest] = normalize_choices(
                    value, "qsiprep.ignore", QSIPREP_IGNORE_CHOICES
                )
                continue
            if dest == "QSIPREP_GPU":
                gpu = normalize_choices(value, "qsiprep.gpu", QSIPREP_GPU_CHOICES)
                parts = gpu.split()
                if len(parts) > 1 and {"all", "none"}.intersection(parts):
                    fail("qsiprep.gpu 'all' and 'none' must be used alone.")
                env[dest] = gpu
                continue
            if dest in YES_NO_KEYS:
                env[dest] = normalize_yes_no(value, YES_NO_KEYS[dest])
                continue
            env[dest] = value
    return env


def merge_group_settings(
    pipeline: str, defaults: Mapping[str, Any], group_body: Mapping[str, Any]
) -> dict[str, Any]:
    recipe = deep_merge(defaults, group_body)
    # A group can migrate either key independently of the inherited defaults.
    group_qsi = group_body.get("qsiprep")
    if isinstance(group_qsi, dict):
        if group_qsi.get("output_spaces") is not None and "output_res" not in group_qsi:
            recipe["qsiprep"].pop("output_res", None)
        elif (
            group_qsi.get("output_res") is not None and "output_spaces" not in group_qsi
        ):
            recipe["qsiprep"].pop("output_spaces", None)
    env = dict(PIPELINE_DEFAULTS[pipeline])
    env.update(recipe_settings(recipe))
    return env


@dataclass
class GroupRecipe:
    name: str
    site: str
    subjects: list[str]
    settings: dict[str, Any]


STAGE_FLAGS = {
    "qsiprep": (("RUN_QSIPREP", "qsiprep.run"), ("RUN_QSIRECON", "qsirecon.run")),
    "fmriprep": (("RUN_FMRIPREP", "fmriprep.run"), ("RUN_XCPD", "xcpd.run")),
}


def resolve_groups(
    pipeline: str,
    base: Path,
    *,
    subjects_path: Path | None,
    config_path: Path | None,
    ids: list[str],
    group_filter: str | None,
    skip: set[str],
) -> list[GroupRecipe]:
    grouped, groups = load_subject_groups(subjects_path, ids)
    discover = not groups
    if discover:
        groups[IMPLICIT_GROUP] = []

    requested = list(
        dict.fromkeys(
            name.strip() for name in (group_filter or "").split(",") if name.strip()
        )
    )
    if requested:
        if not grouped:
            fail("--groups requires a grouped subject JSON (object of lists).")
        missing = [name for name in requested if name not in groups]
        if missing:
            fail(
                "Requested --groups not present in subject JSON: " + ", ".join(missing)
            )
        groups = {name: groups[name] for name in requested}

    defaults = {}
    config_groups = {}
    if config_path is not None:
        config = load_config(config_path)
        defaults = config.get("defaults") or {}
        config_groups = config.get("groups")
        if not isinstance(defaults, dict):
            fail("Config 'defaults' must be a mapping.")
        if not isinstance(config_groups, dict):
            fail(f"Config 'groups' must be a mapping: {config_path}")
        missing = [name for name in groups if name not in config_groups]
        if missing:
            fail("Subject group(s) missing from config 'groups': " + ", ".join(missing))
    elif grouped:
        fail("A --config YAML/TOML file is required for grouped subject JSON.")

    recipes = []
    for name, subjects in groups.items():
        body = config_groups.get(name)
        if body is None:
            body = {}
        if not isinstance(body, dict):
            fail(f"Config group {name!r} must be a mapping.")
        settings = merge_group_settings(pipeline, defaults, body)
        stages = STAGE_FLAGS.get(pipeline, ())
        for flag, key in stages:
            value = settings[flag]
            if flag in skip:
                value = "no"
            elif value == "":
                value = "yes"
            settings[flag] = normalize_yes_no(value, key)
        if stages and all(settings[flag] == "no" for flag, _ in stages):
            fail(f"Cannot skip both stages of {pipeline} for group {name!r}.")

        source = subject_input(pipeline, settings)
        input_dir = base / source.folder
        if not input_dir.is_dir():
            fail(f"{source.label} directory not found for group {name!r}: {input_dir}")
        if source.needs_bids and source.folder != "bids" and not (base / "bids").is_dir():
            fail(f"BIDS directory not found for FreeSurfer in group {name!r}: {base / 'bids'}")
        if discover:
            subjects = discover_subjects(input_dir, hcp=source.hcp)
        else:
            for subject in subjects:
                source.validate_subject(subject)
        recipes.append(
            GroupRecipe(
                name, name if grouped else "", list(dict.fromkeys(subjects)), settings
            )
        )
    return recipes
