"""Exercise the submit CLI and the Python script Slurm receives."""

from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from neuroimaging.slurm.state import ArrayPlan


FAKE_EXTERNAL = r'''
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
tool = Path(sys.argv[0]).name
with open(os.environ["CALLS"], "a") as stream:
    print(json.dumps([tool, *args]), file=stream)
if tool == "sbatch":
    launches = Path(os.environ["LAUNCHES"])
    index = len(list(launches.glob("*.py")))
    (launches / f"{index}.py").write_text(sys.stdin.read())
    print(f"Submitted batch job {index + 1}")
elif tool == "modulecmd":
    print("import os")
    print("os.environ['MOCK_MODULE_LOADED'] = 'yes'")
    print("_mlstatus = True")
elif tool == "recon-all":
    assert os.environ["MOCK_MODULE_LOADED"] == "yes"
    subject = args[args.index("-subject") + 1]
    fs_dir = Path(args[args.index("-sd") + 1])
    (fs_dir / subject).mkdir(parents=True)
elif tool == "apptainer":
    image_index = next(i for i, arg in enumerate(args) if arg.endswith(".sif"))
    image = Path(args[image_index]).stem
    if image == "freesurfer":
        subject = args[args.index("-subject") + 1]
        fs_dir = Path(args[args.index("-sd") + 1])
        (fs_dir / subject).mkdir(parents=True)
        sys.exit(0)
    output = Path(args[image_index + 2])
    subject = "sub-" + args[args.index("--participant-label") + 1]
    if image == "qsirecon":
        output /= "derivatives/qsirecon-MRtrix3_fork-SS3T_act-HSVS"
    subject_dir = output / subject
    subject_dir.mkdir(parents=True, exist_ok=True)
    if image == "qsirecon":
        (subject_dir / "tracks.tck.gz").touch()
        (subject_dir / "matrix.tsv").touch()
    work = Path(args[args.index("--work-dir") + 1])
    (work / f"{image}_wf").mkdir(parents=True, exist_ok=True)
    if image == "xcpd":
        func = subject_dir / "ses-01/func"
        func.mkdir(parents=True, exist_ok=True)
        (func / "clean.nii.gz").touch()
        (func / "clean.tsv").touch()
    sys.exit(17 if image == os.environ.get("FAIL_IMAGE") else 0)
'''


class SlurmTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.base = self.root / "data with spaces"
        self.base.mkdir()
        self.license = self.root / "license.txt"
        self.license.touch()
        self.templateflow = self.root / ".cache" / "templateflow"
        self.work = self.base / "work"
        self.launches = self.root / "launches"
        self.launches.mkdir()
        self.events = self.root / "calls.jsonl"
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        for tool in ("sbatch", "apptainer", "modulecmd", "recon-all"):
            path = bin_dir / tool
            path.write_text(f"#!{sys.executable}\n{FAKE_EXTERNAL}")
            path.chmod(0o755)
        self.env = dict(
            os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", LMOD_CMD=str(bin_dir / "modulecmd"),
            HOME=str(self.root), CALLS=str(self.events), LAUNCHES=str(self.launches),
        )
        for image in ("qsiprep", "qsirecon", "fmriprep", "xcpd", "freesurfer"):
            (self.root / f"{image}.sif").touch()

    def submit(self, pipeline, *args, expected=0, include_license=True):
        license_args = ["--fs-license", str(self.license)] if include_license else []
        result = subprocess.run(
            [
                sys.executable, "-m", "neuroimaging.slurm.submit", pipeline, str(self.base),
                *license_args, "--mail-user=", *args,
            ],
            env=self.env, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def worker(self, batch, index=0, *, expected=0, fail_image=""):
        script = self.launches / f"{batch}.py"
        self.assertEqual(script.read_text().splitlines()[0], f"#!{sys.executable} -u")
        result = subprocess.run(
            [sys.executable, str(script)],
            env=dict(self.env, SLURM_ARRAY_TASK_ID=str(index), FAIL_IMAGE=fail_image),
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def calls(self, tool):
        return [
            args for record in self.events.read_text().splitlines()
            for name, *args in [json.loads(record)] if name == tool
        ]

    def assert_runtime_summary(self, result, ran, skipped=()):
        _, heading, summary = result.stdout.rpartition("Runtime summary\n")
        self.assertTrue(heading, result.stdout)
        rows = dict(line.strip().split(": ", 1) for line in summary.strip().splitlines())
        self.assertEqual(next(reversed(rows)), "Total runtime")
        duration = r"^(?:\d+ days?, )?\d+:[0-5]\d:[0-5]\d(?:\.\d+)?$"
        for step in (*ran, "Total runtime"):
            self.assertRegex(rows[step], duration)
        for step in skipped:
            self.assertEqual(rows[step], "skipped")

    def assert_templateflow_bind(self, command, cache, target):
        binds = command[command.index("--bind") + 1].split(",")
        self.assertIn(f"{cache}:{target}", binds)
        env_index = command.index(f"TEMPLATEFLOW_HOME={target}")
        self.assertEqual(command[env_index - 1], "--env")

    def assert_work_dir(self, command, root, subject):
        binds = command[command.index("--bind") + 1].split(",")
        self.assertIn(f"{root}:{root}", binds)
        self.assertEqual(command[command.index("--work-dir") + 1], str(root / subject))

    def test_qsiprep_sdc_reference_default_and_overrides(self):
        recipe = self.root / "sdc.yaml"
        recipe.write_text("""
defaults:
  qsiprep:
    sdc_anat_reference: none
groups:
  default:
    qsiprep:
      sdc_anat_reference: invt1w
""")
        cases = (
            ((), "synb0", None),
            (("--config", recipe), "invt1w", "syn"),
            (("--config", recipe, "--sdc-anat-reference", "none"), "none", None),
            (("--sdc-anat-reference", "t2w"), "t2w", "unpile"),
        )
        for batch, (options, reference, method) in enumerate(cases):
            with self.subTest(reference=reference):
                subject = f"sub-{batch:03d}"
                (self.base / "bids" / subject).mkdir(parents=True)
                self.submit(
                    "qsiprep", subject, "--skip-qsirecon", "--qsiprep-sif",
                    self.root / "qsiprep.sif", *options,
                )
                self.worker(batch)
                command = self.calls("apptainer")[-1]
                self.assertEqual(command.count("--sdc-anat-reference"), 1)
                self.assertEqual(command[command.index("--sdc-anat-reference") + 1], reference)
                self.assertNotIn("--force", command)
                if method:
                    self.assertEqual(command[command.index("--sdc-fieldmapless-method") + 1], method)

    def test_submission_timestamp_for_each_pipeline(self):
        (self.base / "bids/sub-001").mkdir(parents=True)
        cases = {
            "qsiprep": (
                "--qsiprep-sif", self.root / "qsiprep.sif",
                "--qsirecon-sif", self.root / "qsirecon.sif",
            ),
            "fmriprep": (
                "--fmriprep-sif", self.root / "fmriprep.sif",
                "--xcpd-sif", self.root / "xcpd.sif",
            ),
            "freesurfer": (),
        }
        for pipeline, options in cases.items():
            with self.subTest(pipeline=pipeline):
                before = datetime.now().astimezone()
                self.submit(pipeline, "001", *options)
                after = datetime.now().astimezone()
                [path] = (self.base / "logs").rglob(f"array_{pipeline}_*.json")
                data = json.loads(path.read_text())
                self.assertEqual(next(iter(data)), "submitted_at")
                timestamp = datetime.fromisoformat(data["submitted_at"])
                self.assertEqual(
                    data["submitted_at"], timestamp.astimezone().isoformat(timespec="microseconds"),
                )
                self.assertLessEqual(before, timestamp)
                self.assertLessEqual(timestamp, after)

                # Already queued workers can receive a plan written before this field existed.
                del data["submitted_at"]
                path.write_text(json.dumps(data))
                legacy_plan = ArrayPlan.read(path)
                self.assertEqual(legacy_plan.subjects, ["001"])
                self.assertIsNone(legacy_plan.submitted_at)

    def test_qsirecon_only_uses_derivatives_and_keeps_queued_subject_indices(self):
        prep = self.base / "qsiprep"
        for label in ("sub-002", "sub-004", "100307"):
            (prep / label).mkdir(parents=True)
        (prep / "sub-report.html").touch()
        config = self.root / "recon.yaml"
        config.write_text(f"""
defaults:
  freesurfer:
    license: {self.license}
  qsiprep:
    run: no
  qsirecon:
    sif: {self.root / 'qsirecon.sif'}
groups:
  default: {{}}
""")
        self.submit("qsiprep", "--config", str(config), include_license=False)
        (prep / "sub-001").mkdir()
        self.submit("qsiprep", "--skip-qsiprep", "--qsirecon-sif", str(self.root / "qsirecon.sif"))
        self.worker(0, 1)
        [command] = self.calls("apptainer")
        self.assertEqual(command[command.index("--participant-label") + 1], "004")
        self.assert_work_dir(command, self.work, "sub-004")
        self.assertIn(str(prep), command)
        self.assertFalse(any(str(self.base / "bids") in arg for arg in command))
        self.assertTrue((prep / "sub-004").is_dir())
        out = self.base / "qsirecon/derivatives/qsirecon-MRtrix3_fork-SS3T_act-HSVS/sub-004"
        self.assertEqual([path.name for path in out.iterdir()], ["matrix.tsv"])
        self.assertEqual(
            (self.base / "logs/qsi/completed_qsirecon.txt").read_text(), "004\n",
        )
        self.submit("qsiprep", "--config", str(config))
        arrays = self.calls("sbatch")
        self.assertIn("--array=0-2%96", arrays[1])
        self.assertIn("--array=0-1%96", arrays[2])

    def test_hcp_discovery_preserves_mixed_subject_ids_in_bids(self):
        source = self.base / "bids"
        subject = "AABC-001_V1"
        subjects = ["100206", "100307", "100abc", subject, "Participant", "１２３"]
        for name in (*subjects, "sub-100408", "logs", "derivatives", ".staging"):
            (source / name / "MNINonLinear").mkdir(parents=True)
        (source / "100500").touch()
        cases = (("qsiprep", "qsirecon", "hcpya"), ("fmriprep", "xcpd", "hcp"))
        for batch, (pipeline, stage, input_type) in enumerate(cases):
            with self.subTest(input_type=input_type):
                image = self.root / f"{stage}.sif"
                config = self.root / f"{stage}.yaml"
                config.write_text(f"""
defaults:
  {pipeline}:
    run: no
  {stage}:
    input_type: {input_type}
    sif: {image}
groups:
  default: {{}}
""")
                self.submit(pipeline, "--config", config)
                [path] = (self.base / "logs").rglob(f"array_{pipeline}_*.json")
                plan = ArrayPlan.read(path)
                self.assertEqual(plan.subjects, subjects)
                self.worker(batch, subjects.index(subject))
                command = self.calls("apptainer")[-1]
                start = command.index(str(image)) + 1
                self.assertEqual(command[start:start + 2], [str(source), str(self.base / stage)])
                binds = command[command.index("--bind") + 1].split(",")
                source_binds = [bind for bind in binds if bind.startswith(f"{source}:")]
                self.assertEqual(source_binds, [f"{source}:{source}:ro"])
                self.assertEqual(command[command.index("--input-type") + 1], input_type)
                self.assertEqual(command[command.index("--participant-label") + 1], subject)
                self.assert_work_dir(command, self.work, f"sub-{subject}")
                self.assertFalse(any(str(self.base / pipeline) in bind for bind in binds))
                self.assertFalse((self.base / pipeline).exists())
                self.assertTrue((source / subject / "MNINonLinear").is_dir())
                self.assertEqual(Path(plan.completed_log).read_text(), f"{subject}\n")
                result = self.submit(pipeline, "--config", config, f"sub-{subject}")
                self.assertIn("No arrays submitted.", result.stdout)

    def test_invalid_explicit_hcp_id_fails_before_submission(self):
        (self.base / "bids").mkdir()
        config = self.root / "hcp.yaml"
        config.write_text("groups:\n  default:\n    qsirecon:\n      input_type: hcpya\n")
        result = self.submit(
            "qsiprep", "--skip-qsiprep", "--config", config, "sub-..",
            "--qsirecon-sif", self.root / "qsirecon.sif", expected=1,
        )
        self.assertIn("Invalid HCP subject", result.stderr)
        self.assertFalse(self.events.exists())

    def test_xcpd_only_discovers_fmriprep_derivatives_without_bids(self):
        prep = self.base / "fmriprep"
        (prep / "sub-002").mkdir(parents=True)
        (prep / "100307").mkdir()
        self.submit("fmriprep", "--skip-fmriprep", "--xcpd-sif", self.root / "xcpd.sif")
        self.assertIn("--array=0-0%96", self.calls("sbatch")[0])
        self.worker(0)
        [command] = self.calls("apptainer")
        self.assertIn(str(prep), command)
        self.assertEqual(command[command.index("--participant-label") + 1], "002")
        self.assertFalse(any(str(self.base / "bids") in arg for arg in command))
        self.assertTrue((prep / "sub-002").is_dir())

    def test_xcpd_with_freesurfer_still_requires_bids(self):
        (self.base / "fmriprep/sub-002").mkdir(parents=True)
        config = self.root / "recon_all.yaml"
        config.write_text("""
groups:
  default:
    fmriprep: {run: no, run_freesurfer: yes}
    freesurfer: {mode: apptainer}
""")
        options = (
            "--config", config, "--freesurfer-sif", self.root / "freesurfer.sif",
            "--xcpd-sif", self.root / "xcpd.sif",
        )
        result = self.submit("fmriprep", *options, expected=1)
        self.assertIn("BIDS directory not found", result.stderr)
        self.assertFalse(self.events.exists())

        bids = self.base / "bids"
        (bids / "sub-001").mkdir(parents=True)
        (bids / "sub-002/anat").mkdir(parents=True)
        (bids / "sub-002/anat/sub-002_T1w.nii.gz").touch()
        self.submit("fmriprep", *options)
        self.worker(0)
        fs, xcpd = self.calls("apptainer")
        self.assertIn(f"{bids}:{bids}:ro", fs[fs.index("--bind") + 1].split(","))
        self.assertEqual(xcpd[xcpd.index("--participant-label") + 1], "002")

    def test_grouped_toml_sets_stage_resource_and_constraint_per_array(self):
        (self.base / "bids/sub-001").mkdir(parents=True)
        (self.base / "qsiprep/sub-002").mkdir(parents=True)
        (self.base / "bids/100307").mkdir()
        (self.base / "bids/sub-100307").mkdir()
        (self.base / "qsiprep/sub-100307").mkdir()
        subjects = self.root / "groups.json"
        subjects.write_text('{"prepare": ["sub-001"], "reconstruct": ["002"], "hcp": ["sub-100307"]}')
        config = self.root / "mixed.toml"
        config.write_text(f"""
[defaults.slurm]
constraints = "gpu:a40|gpu:l40s"
[defaults.qsiprep]
sif = "{self.root / 'qsiprep.sif'}"
gpu = ["eddy"]
[defaults.qsirecon]
sif = "{self.root / 'qsirecon.sif'}"
[groups.prepare.qsirecon]
run = false
[groups.reconstruct.qsiprep]
run = false
[groups.hcp.qsiprep]
run = false
[groups.hcp.qsirecon]
input_type = "hcpya"
delete_qsiprep = true
""")
        self.submit("qsiprep", "--subjects", str(subjects), "--config", str(config), "--constraint=")
        self.assertTrue(self.templateflow.is_dir())
        prep_args, recon_args, hcp_args = self.calls("sbatch")
        self.assertIn("--gpus=1", prep_args)
        self.assertNotIn("--gpus=1", recon_args)
        for args in (prep_args, recon_args, hcp_args):
            self.assertFalse(any(arg.startswith("--constraint=") for arg in args))
        self.assert_runtime_summary(self.worker(0), ("QSIPrep",), skipped=("QSIRecon",))
        self.assert_runtime_summary(self.worker(1), ("QSIRecon", "Teardown"), skipped=("QSIPrep",))
        self.worker(2)
        prep, recon, hcp = self.calls("apptainer")
        self.assertEqual(hcp[hcp.index("--participant-label") + 1], "100307")
        self.assertEqual(hcp[hcp.index("--input-type") + 1], "hcpya")
        self.assertIn(str(self.base / "bids"), hcp)
        self.assertTrue((self.base / "bids/100307").is_dir())
        self.assertTrue((self.base / "bids/sub-100307").is_dir())
        self.assertTrue((self.base / "qsiprep/sub-100307").is_dir())
        for command in (prep, recon, hcp):
            self.assert_templateflow_bind(command, self.templateflow, self.templateflow)
        self.assertIn("--nv", prep)
        self.assertIn(str(self.base / "bids"), prep)
        self.assertNotIn("--nv", recon)
        self.assertIn(str(self.base / "qsiprep"), recon)

    def test_fmriprep_and_xcpd_only_completion_and_failure_cleanup(self):
        (self.base / "bids/sub-001").mkdir(parents=True)
        config = self.root / "fmri.yaml"
        config.write_text(f"""
defaults:
  work:
    dir: none
  fmriprep:
    sif: {self.root / 'fmriprep.sif'}
    delete_on_failure: yes
  xcpd:
    sif: {self.root / 'xcpd.sif'}
    delete_on_failure: yes
    delete_func_niftis: yes
    despike: n
groups:
  default: {{}}
""")
        self.submit("fmriprep", "--config", str(config), "sub-001", "--skip-xcpd")
        self.assertTrue(self.templateflow.is_dir())
        self.assert_runtime_summary(self.worker(0), ("fMRIPrep",), skipped=("FreeSurfer", "xcp_d"))
        work = self.work / "sub-001"
        self.assertFalse(work.exists())
        self.assertTrue((self.base / "fmriprep/sub-001").exists())
        self.assertEqual((self.base / "logs/fmri/completed_fmriprep.txt").read_text(), "001\n")
        self.submit("fmriprep", "--config", str(config), "--skip-fmriprep")
        work.mkdir()
        (work / "from_previous_run").touch()
        failed = self.worker(1, expected=1, fail_image="xcpd")
        self.assert_runtime_summary(failed, ("xcp_d", "Teardown"), skipped=("fMRIPrep",))
        self.assertFalse((work / "from_previous_run").exists())
        self.assertTrue((work / "xcpd_wf").is_dir())
        for command in self.calls("apptainer"):
            self.assert_templateflow_bind(command, self.templateflow, "/opt/templateflow")
            self.assert_work_dir(command, self.work, "sub-001")
        self.assertTrue((self.base / "fmriprep/sub-001").exists())
        self.assertFalse((self.base / "xcpd/sub-001").exists())
        self.assertEqual((self.base / "logs/fmri/completed_subjects.txt").read_text(), "")
        self.worker(1)
        self.assertFalse(work.exists())
        self.assertTrue((self.base / "fmriprep/sub-001").exists())
        func = self.base / "xcpd/sub-001/ses-01/func"
        self.assertEqual([file.name for file in func.iterdir()], ["clean.tsv"])
        self.assertEqual((self.base / "logs/fmri/completed_subjects.txt").read_text(), "001\n")

    def test_work_dir_inheritance_override_and_null_for_both_pipelines(self):
        (self.base / "bids").mkdir()
        subjects = self.root / "groups.json"
        subjects.write_text('{"inherited": ["001"], "custom": ["002"], "reset": ["003"]}')
        config = self.root / "work.yaml"
        config.write_text(f"""
defaults:
  work:
    dir: ~/shared
groups:
  inherited: {{}}
  custom:
    work:
      dir: {self.root / 'custom work'}
  reset:
    work:
      dir: null
""")
        roots = (self.root / "shared", self.root / "custom work", self.work)
        pipelines = (("qsiprep", "qsirecon"), ("fmriprep", "xcpd"))
        for batch, (pipeline, second_stage) in enumerate(pipelines):
            with self.subTest(pipeline=pipeline):
                self.submit(
                    pipeline, "--subjects", subjects, "--config", config,
                    f"--{pipeline}-sif", self.root / f"{pipeline}.sif",
                    f"--{second_stage}-sif", self.root / f"{second_stage}.sif",
                )
                for index, root in enumerate(roots):
                    self.assertTrue(root.is_dir())
                    self.worker(batch * len(roots) + index)
                    for command in self.calls("apptainer")[-2:]:
                        self.assert_work_dir(command, root, f"sub-{index + 1:03d}")

    def test_invalid_work_dir_fails_before_submission(self):
        (self.base / "bids/sub-001").mkdir(parents=True)
        config = self.root / "invalid.yaml"
        config.write_text("defaults:\n  work:\n    dir: [foo, bar]\ngroups:\n  default: {}\n")
        result = self.submit(
            "qsiprep", "--config", config, "--skip-qsirecon",
            "--qsiprep-sif", self.root / "qsiprep.sif", expected=1,
        )
        self.assertIn("work.dir", result.stderr)
        self.assertFalse(self.events.exists())

    def test_functional_resume_and_cleanup_between_stages(self):
        (self.base / "bids/sub-001").mkdir(parents=True)
        work = self.work / "sub-001"
        work.mkdir(parents=True)
        (work / "from_previous_run").touch()
        config = self.root / "resume.yaml"
        config.write_text("defaults:\n  work:\n    clean: no\ngroups:\n  default: {}\n")
        self.submit(
            "fmriprep", "001", "--config", config, "--fmriprep-sif", self.root / "fmriprep.sif",
            "--xcpd-sif", self.root / "xcpd.sif",
        )
        self.worker(0, expected=17, fail_image="fmriprep")
        self.assertTrue((work / "from_previous_run").is_file())
        self.assertTrue((work / "fmriprep_wf").is_dir())

        self.worker(0, expected=1, fail_image="xcpd")
        self.assertFalse((work / "from_previous_run").exists())
        self.assertFalse((work / "fmriprep_wf").exists())
        self.assertTrue((work / "xcpd_wf").is_dir())
        self.assertNotIn("--clean-workdir", self.calls("apptainer")[-1])

    def test_keep_work_across_successful_stages(self):
        (self.base / "bids/sub-001").mkdir(parents=True)
        config = self.root / "keep.yaml"
        config.write_text("defaults:\n  work:\n    keep: yes\ngroups:\n  default: {}\n")
        cases = (
            ("fmriprep", "xcpd", ("--config", config)),
            ("qsiprep", "qsirecon", ("--keep-work-dir",)),
        )
        for batch, (pipeline, second_stage, options) in enumerate(cases):
            with self.subTest(pipeline=pipeline):
                work_root = self.root / f"{pipeline}-work"
                work = work_root / "sub-001"
                work.mkdir(parents=True)
                (work / "from_previous_run").touch()
                self.submit(
                    pipeline, "001", *options, "--work-dir", work_root,
                    f"--{pipeline}-sif", self.root / f"{pipeline}.sif",
                    f"--{second_stage}-sif", self.root / f"{second_stage}.sif",
                )
                self.worker(batch)
                self.assertTrue((work / "from_previous_run").is_file())
                self.assertTrue((work / f"{pipeline}_wf").is_dir())
                self.assertTrue((work / f"{second_stage}_wf").is_dir())
                if second_stage == "xcpd":
                    self.assertNotIn("--clean-workdir", self.calls("apptainer")[-1])

    def test_freesurfer_module_and_container_modes(self):
        anat = self.base / "bids/sub-001/ses-01/anat"
        anat.mkdir(parents=True)
        (anat / "sub-001_ses-01_T1w.nii.gz").touch()
        anat = self.base / "bids/sub-002/anat"
        anat.mkdir(parents=True)
        (anat / "sub-002_T1w.nii.gz").touch()
        self.submit("freesurfer", "sub-001")
        self.assertFalse(self.templateflow.exists())
        self.assert_runtime_summary(self.worker(0), ("FreeSurfer",))
        alias = self.base / "freesurfer/sub-001_ses-01"
        self.assertEqual(alias.readlink(), Path("sub-001"))
        [module_cmd] = self.calls("modulecmd")
        self.assertEqual(module_cmd[:2], ["python", "load"])
        config = self.root / "fs.yaml"
        config.write_text(f"""
defaults:
  fmriprep:
    run_freesurfer: yes
  freesurfer:
    mode: apptainer
    sif: {self.root / 'freesurfer.sif'}
groups:
  default: {{}}
""")
        self.submit("freesurfer", "--config", str(config))
        self.assert_runtime_summary(self.worker(1), ("FreeSurfer",))
        self.assertTrue((self.base / "freesurfer/sub-002").is_dir())
        self.assertEqual((self.base / "logs/fs/completed_freesurfer.txt").read_text(), "001\n002\n")

        self.submit(
            "fmriprep", "002", "--config", config,
            "--fmriprep-sif", self.root / "fmriprep.sif", "--xcpd-sif", self.root / "xcpd.sif",
        )
        self.assert_runtime_summary(self.worker(2), ("FreeSurfer", "fMRIPrep", "xcp_d", "Teardown"))

    def test_missing_qsirecon_input_fails_before_submission(self):
        (self.base / "bids/sub-001").mkdir(parents=True)
        result = self.submit("qsiprep", "--skip-qsiprep", expected=1)
        self.assertIn("QSIPrep derivatives directory not found", result.stderr)
        self.assertFalse(self.events.exists())
        self.assertFalse((self.base / "qsiprep").exists())

    def test_missing_required_paths_fail_before_submission(self):
        (self.base / "bids/sub-001").mkdir(parents=True)
        (self.base / "qsiprep/sub-001").mkdir(parents=True)
        (self.base / "fmriprep/sub-001").mkdir(parents=True)
        result = self.submit("freesurfer", include_license=False, expected=1)
        self.assertIn("freesurfer.license is required", result.stderr)
        self.assertIn("--fs-license", result.stderr)

        config = self.root / "fs.yaml"
        config.write_text("defaults:\n  freesurfer:\n    mode: apptainer\ngroups:\n  default: {}\n")
        cases = (
            ("qsiprep", "--skip-qsirecon", "qsiprep"),
            ("qsiprep", "--skip-qsiprep", "qsirecon"),
            ("fmriprep", "--skip-xcpd", "fmriprep"),
            ("fmriprep", "--skip-fmriprep", "xcpd"),
            ("freesurfer", f"--config={config}", "freesurfer"),
        )
        for pipeline, option, stage in cases:
            with self.subTest(stage=stage):
                result = self.submit(pipeline, option, expected=1)
                self.assertIn(f"{stage}.sif is required", result.stderr)
                self.assertIn(f"--{stage}-sif", result.stderr)
        self.assertFalse(self.events.exists())

    def test_cli_paths_override_recipe_paths(self):
        (self.base / "qsiprep/sub-001").mkdir(parents=True)
        config = self.root / "recon.yaml"
        config.write_text(f"""
defaults:
  freesurfer:
    license: {self.root / 'missing-license.txt'}
  qsirecon:
    sif: {self.root / 'missing-qsirecon.sif'}
  work:
    dir: {self.root / 'recipe work'}
groups:
  default: {{}}
""")
        image = self.root / "qsirecon.sif"
        cache = self.root / "custom cache"
        work = self.root / "cli work"
        self.submit(
            "qsiprep", "--skip-qsiprep", "--config", str(config), "--qsirecon-sif", str(image),
            "--templateflow-home", str(cache), "--work-dir", work,
        )
        self.assertTrue(cache.is_dir())
        self.assertFalse(self.templateflow.exists())
        self.worker(0)
        [command] = self.calls("apptainer")
        self.assert_templateflow_bind(command, cache, cache)
        self.assert_work_dir(command, work, "sub-001")
        self.assertIn(str(image), command)
        self.assertEqual(command[command.index("--fs-license-file") + 1], str(self.license))
        self.assertIn(f"{self.license}:{self.license}:ro", command[command.index("--bind") + 1])
