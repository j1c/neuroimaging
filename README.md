# Neuroimaging

## Slurm preprocessing and reconstruction

Run from an installed Python 3.12+ environment on the cluster. With `uv`, run
`uv sync` from this checkout on a shared filesystem. The login node needs
`sbatch`. Compute nodes use the same Python interpreter and installation, and
need Apptainer for container mode. For FreeSurfer module mode, submit from a login
environment with Lmod or Environment Modules initialized.

Every submission requires a FreeSurfer license file. Set
`defaults.freesurfer.license` in the recipe or pass `--fs-license`. Each
enabled container stage also requires a SIF file. Set `sif` in the stage's
recipe section or pass `--qsiprep-sif`, `--qsirecon-sif`, `--fmriprep-sif`,
`--xcpd-sif`, or `--freesurfer-sif`. FreeSurfer module mode needs the license
file. FreeSurfer Apptainer mode also needs a SIF.

Use `defaults` for paths shared across groups and `groups.<name>` to
override them. CLI paths override recipe paths for all selected groups. Fill in
the required paths before running the examples that use a recipe.

```bash
uv run neuroimaging-slurm qsiprep /scratch/dataset \
  --config examples/slurm/qsiprep.example.yaml \
  --subjects groups.json --groups two_unique_bvals

uv run neuroimaging-slurm qsiprep /scratch/dataset --skip-qsiprep \
  --qsirecon-sif /path/to/qsirecon.sif --fs-license /path/to/license.txt
uv run neuroimaging-slurm fmriprep /scratch/dataset --skip-xcpd sub-001 \
  --fmriprep-sif /path/to/fmriprep.sif --fs-license /path/to/license.txt
uv run neuroimaging-slurm freesurfer /scratch/dataset \
  --config examples/slurm/freesurfer.example.yaml
```

Use the same YAML or TOML recipes and JSON subject files as the original
`emergeprep/scripts/refactored` launchers. For ADNI and PPMI, pass the existing
cohort's recipe and subject paths to the appropriate command above. The
[fMRIPrep recipe](examples/slurm/fmriprep.example.yaml) includes the xcp_d and
optional FreeSurfer settings. Use `--skip-fmriprep` for xcp_d only or
`--skip-qsirecon` for QSIPrep only. Stage-specific skips can also be set in a recipe.

QSIPrep uses `--sdc-anat-reference synb0` by default for diffusion series that
lack a usable fieldmap or reverse phase-encoded acquisition. SynB0 requires a
T1w image and the DWI metadata `PhaseEncodingDirection` and `TotalReadoutTime`.
Set `qsiprep.sdc_anat_reference` under `defaults` or a recipe group, or pass
`--sdc-anat-reference` on the submission command line to override all selected
groups. Use `none` to disable the anatomical fallback. The launcher pairs
`invt1w` with `syn` and `t2w` with `unpile`. [QSIPrep correction options](https://qsiprep.readthedocs.io/en/latest/running.html#susceptibility-distortion-correction)

With no subject list or positional labels, QSIPrep, fMRIPrep and standalone
FreeSurfer discover `BASE_DIR/bids/sub-*` directories. When you skip preprocessing,
the launcher discovers subjects directly in the input directories below.

| Skipped stage | Recipe setting | Subject directory |
| --- | --- | --- |
| QSIPrep | `qsirecon.input_type: qsiprep` | `BASE_DIR/qsiprep/sub-<id>/` |
| QSIPrep | `qsirecon.input_type: hcpya` | `BASE_DIR/bids/<id>/` |
| fMRIPrep | `xcpd.input_type: fmriprep` | `BASE_DIR/fmriprep/sub-<id>/` |
| fMRIPrep | `xcpd.input_type: hcp` | `BASE_DIR/bids/<id>/` |

Skip QSIPrep with `qsiprep.run: "no"` or `--skip-qsiprep`. Skip fMRIPrep
with `fmriprep.run: "no"` or `--skip-fmriprep`. When using existing QSIPrep
or fMRIPrep derivatives, you need `BASE_DIR/bids/` only if you also enable
FreeSurfer's `recon-all`.

For both HCP modes, place subject folders directly under `BASE_DIR/bids/`.
The launcher passes the full folder name, such as `100307` or `AABC-001_V1`,
as the participant ID. You can also supply that ID with an optional `sub-`
prefix on the command line or in JSON. Discovery skips files, hidden folders,
`sub-*` BIDS folders, and the dataset directories `code`, `derivatives`, `logs`,
`phenotype`, `sourcedata` and `stimuli`.

The launcher mounts `BASE_DIR/bids/` read-only for QSIRecon and XCP-D and
ignores `qsirecon.delete_qsiprep` for HCP-YA.

Grouped JSON selects one Slurm array per group and requires a matching recipe
key. Recipe groups inherit nested settings from `defaults`. Discovery, positional
labels and flat JSON lists use `groups.default` when a recipe is supplied.

QSIPrep, QSIRecon, fMRIPrep and XCP-D share the submitting user's
`~/.cache/templateflow` directory. The launcher creates it before submitting
jobs. Use `--templateflow-home PATH` to select another cache visible to the
compute nodes. Before a parallel array or an offline run, download the required
templates into that cache once on a node with internet access. This avoids
multiple tasks downloading the same file at the same time.

Run the prefetch script on a login or transfer node with the `templateflow`
CLI or `uvx` available.

```bash
scripts/prefetch_templateflow.sh
```

By default it fetches all indexed files for five common adult templates,
`MNI152NLin2009cAsym`, `MNI152NLin6Asym`, `OASIS30ANTs`, `fsaverage` and
`fsLR`. Whole-template downloads can be large. To fetch only specific
templates, pass their IDs, for example `scripts/prefetch_templateflow.sh MNIInfant`.
The script honors `TEMPLATEFLOW_HOME`. To use a custom cache for both prefetch
and Slurm, pass the same `--templateflow-home PATH` to both commands.

QSIPrep and QSIRecon share a work directory for each subject, as do fMRIPrep
and XCP-D. By default, this is `BASE_DIR/work/sub-<id>`, where
`BASE_DIR` is the dataset root passed to the launcher. Set `defaults.work.dir`
to change the work root or `groups.<name>.work.dir` to override it per group.
Omit the setting to inherit the default, or set it to `null` in YAML to use
`BASE_DIR/work`. The CLI option `--work-dir PATH` overrides all selected groups.
Use separate work roots when running both pipelines concurrently for the same
subject so one job cannot clear the other's files.

By default, the launcher clears the subject's work directory at startup and
after each successful stage. A failed stage leaves its work files in place.
To resume with those files and clean up after success, set `work.clean: "no"`
under `defaults` or a recipe group. To keep the directory throughout the run
and after success, set `work.keep: "yes"` or pass `--keep-work-dir`. Retention
takes precedence over `work.clean`. Derivative outputs follow the separate
stage-specific settings.

See `neuroimaging-slurm --help` for work directory and email overrides.

Each array submission writes a JSON plan under `BASE_DIR/logs/`. Its first
field, `submitted_at`, records the submission host's local date and time with
its UTC offset just before `sbatch` runs. The plan also records the subject
order. Keep the plan, checkout and Python environment
accessible until the array and any requeues finish. Existing stage-specific
`completed_*.txt` logs are reused when submitting to the same dataset. The
submit command prints the Slurm job ID and log pattern. Use `squeue -j JOB_ID`
to monitor the array. Each subject's Slurm log ends with a runtime summary
showing elapsed time for each stage that ran and total wall time on the compute
node. The total includes setup and cleanup. Time spent waiting in the Slurm
queue is excluded.

Run the local tests with `uv run python -m unittest discover -s tests`.
