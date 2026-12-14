#!/bin/bash

apptainer build freesurfer-8.2.0.sif docker://freesurfer/freesurfer:8.2.0
apptainer build fmriprep-26.0.0rc1.sif docker://nipreps/fmriprep:26.0.0rc1
apptainer build xcpd-2cbeed4.sif docker://pennlinc/xcp_d:unstable
apptainer build qsirecon-no-exemplars.sif docker://jaewonc78/qsirecon:no-exemplars
apptainer build qsiprep-12dcd94.sif docker://pennlinc/qsiprep:unstable