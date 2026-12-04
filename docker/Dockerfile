FROM docker.io/pennlinc/qsiprep-ants:26.1.2 AS ants

FROM docker.io/library/python:3.11-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 libstdc++6 zlib1g \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ants /opt/ants /opt/ants
ENV PATH="/opt/venv/bin:/opt/ants/bin:${PATH}" \
    ANTSPATH="/opt/ants/bin/" \
    LD_LIBRARY_PATH="/opt/ants/lib" \
    TEMPLATEFLOW_HOME="/opt/templateflow" \
    MPLBACKEND="Agg"

RUN python -m venv /opt/venv \
    && pip install --no-cache-dir \
        "https://github.com/PennLINC/ingress2qsirecon/archive/ce140452b4ed5b89729939b18361b5cf64f35d5c.tar.gz" \
    && pip check \
    && ingress2qsirecon --help \
    && antsRegistration --version

RUN python -c "from templateflow.api import get; get('MNI152NLin2009cAsym', desc='brain', suffix='T1w', resolution=1, extension='.nii.gz'); get('MNI152NLin2009cAsym', desc='brain', suffix='mask', resolution=1, extension='.nii.gz')" \
    && chmod -R a+rX /opt/templateflow

WORKDIR /work
ENTRYPOINT ["/opt/venv/bin/ingress2qsirecon"]
