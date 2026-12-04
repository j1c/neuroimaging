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
