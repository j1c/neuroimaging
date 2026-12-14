#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: prefetch_templateflow.sh [--templateflow-home DIR] [TEMPLATE ...]

Download all indexed files for each selected TemplateFlow template, one template
at a time. The default adult templates for the Slurm pipelines are
MNI152NLin2009cAsym, MNI152NLin6Asym, OASIS30ANTs, fsaverage, and fsLR.
Providing IDs selects only those templates. IDs are case-sensitive.

The cache defaults to $TEMPLATEFLOW_HOME or ~/.cache/templateflow.
Run on an internet-connected node with the templateflow CLI or uvx available.
EOF
}

cache_dir=${TEMPLATEFLOW_HOME:-"$HOME/.cache/templateflow"}
templates=()
while (( $# )); do
    case "$1" in
        --templateflow-home)
            if [[ -z ${2:-} || ${2:-} == -* ]]; then
                echo "--templateflow-home requires a directory." >&2
                exit 2
            fi
            cache_dir=$2
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            templates+=("$1")
            shift
            ;;
    esac
done

if (( ${#templates[@]} == 0 )); then
    templates=(MNI152NLin2009cAsym MNI152NLin6Asym OASIS30ANTs fsaverage fsLR)
fi

if command -v templateflow >/dev/null 2>&1; then
    client=(templateflow)
elif command -v uvx >/dev/null 2>&1; then
    client=(uvx templateflow)
else
    echo "Install the templateflow CLI (python -m pip install templateflow) or uv to run this script." >&2
    exit 1
fi

mkdir -p -- "$cache_dir"
TEMPLATEFLOW_HOME=$(CDPATH= cd -- "$cache_dir" && pwd -P)
export TEMPLATEFLOW_HOME
for template in "${templates[@]}"; do
    printf 'Fetching %s into %s\n' "$template" "$TEMPLATEFLOW_HOME"
    files=$("${client[@]}" get "$template")
    if [[ -z $files ]]; then
        printf 'TemplateFlow returned no files for %s.\n' "$template" >&2
        exit 1
    fi
done
printf 'TemplateFlow cache ready for the selected templates in %s\n' "$TEMPLATEFLOW_HOME"
