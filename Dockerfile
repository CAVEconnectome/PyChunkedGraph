# syntax=docker/dockerfile:1
ARG PYTHON_VERSION=3.14
# python:X-slim is the official upstream image. Pin by digest once a
# known-good build is identified so cache invalidation stays explicit;
# until then, the tag follows the latest 3.14 patch release.
ARG BASE_IMAGE=python:${PYTHON_VERSION}-slim


######################################################
# Stage 1: Requirements
######################################################
# The packages released beside this one change their pins most often. The environment is
# made without those lines and stays cached when they change: a layer is found by the
# content of the files copied into it, whatever became of the stage that made them.
FROM ${BASE_IMAGE} AS pins
WORKDIR /pins
COPY requirements.yml requirements.txt requirements-dev.txt ./
# build-cache-key.sh leaves out the same lines.
RUN grep -E '^(kvdbclient|cave-pipeline)\b' requirements.txt > /ours.txt \
  && sed -i -E '/^(kvdbclient|cave-pipeline)\b/d' requirements.txt


######################################################
# Stage 2: Conda environment
######################################################
FROM ${BASE_IMAGE} AS conda-deps
ENV MAMBA_ROOT_PREFIX=/opt/micromamba

# micromamba is one static binary, so the stage installs no conda distribution.
RUN apt-get update && apt-get install -y build-essential curl bzip2 \
  && curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest \
     | tar -xj -C /usr/local bin/micromamba \
  && rm -rf /var/lib/apt/lists/*

COPY --from=pins /pins ./

# The environment is created at the path the final stage serves it from, so nothing
# relocates it, and both package caches are mounts that stay out of the layer.
# Solve against baseline x86-64. conda picks microarch-optimized builds from the
# *builder's* cpu (graph-tool ships v1/v3/v4 variants), so an image built on an
# AVX-512 host raises SIGILL on import wherever it later lands on an older node.
RUN --mount=type=cache,target=/opt/micromamba/pkgs \
    --mount=type=cache,target=/root/.cache/pip \
    CONDA_OVERRIDE_ARCHSPEC=x86_64 micromamba create -y -p /app/venv -f requirements.yml

# None of the packages left out may come in as another's dependency: it would be a release
# nobody pinned.
RUN ls /app/venv/lib/python*/site-packages > /installed.txt \
  && ! grep -E '^(kvdbclient|cave_pipeline)-' /installed.txt


######################################################
# Stage 3: Packages of ours
######################################################
# A release is downloaded; a commit's archive is compiled, for which the final stage has no
# compiler, and the libraries it uses are put into its wheel, as the final stage has not
# all of them.
FROM ${BASE_IMAGE} AS ours
RUN apt-get update && apt-get install -y --no-install-recommends \
      gcc libc6-dev libnghttp2-dev libssl-dev \
  && rm -rf /var/lib/apt/lists/*
COPY --from=pins /ours.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install auditwheel patchelf \
  && pip wheel --no-deps --wheel-dir /wheels -r ours.txt \
  && find /wheels -name '*-linux_x86_64.whl' \
       -exec auditwheel repair --wheel-dir /wheels {} \; -delete


######################################################
# Stage 4: Bigtable emulator
######################################################
FROM golang:bullseye AS bigtable-emulator
ARG GOOGLE_CLOUD_GO_VERSION=bigtable/v1.19.0
RUN --mount=type=cache,target=/go/pkg/mod \
    --mount=type=cache,target=/root/.cache/go-build \
    git clone --depth=1 --branch="$GOOGLE_CLOUD_GO_VERSION" \
      https://github.com/googleapis/google-cloud-go.git /usr/src \
  && cd /usr/src/bigtable && go install -v ./cmd/emulator


######################################################
# Stage 5: Production
######################################################
FROM ${BASE_IMAGE}
ENV VIRTUAL_ENV=/app/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
# Force ld to resolve libpython3.x.so to the conda venv's copy. The
# slim base ships its own /usr/local/lib/libpython, which the loader
# would otherwise pair with conda-built C extensions, segfaulting in
# PyObject_Hash during the first import.
ENV LD_LIBRARY_PATH="$VIRTUAL_ENV/lib"

RUN apt-get update && apt-get install -y --no-install-recommends \
      nginx supervisor redis-tools procps \
  && (id nginx >/dev/null 2>&1 || useradd -r -d /home/nginx -s /bin/bash nginx) \
  && mkdir -p /etc/uwsgi /home/nginx/.cloudvolume/secrets \
  && chown -R nginx /home/nginx \
  && rm -rf /var/lib/apt/lists/*

COPY --from=conda-deps /app/venv /app/venv
COPY --from=bigtable-emulator /go/bin/emulator /app/venv/bin/cbtemulator
COPY override/gcloud /app/venv/bin/gcloud
COPY override/timeout.conf /etc/nginx/conf.d/timeout.conf
COPY override/nginx.conf /etc/nginx/nginx.conf
COPY override/supervisord.conf /etc/supervisor/conf.d/supervisord.conf
COPY uwsgi.ini /etc/uwsgi/uwsgi.ini

# PyPI wheel bundles the zstd C source; conda-forge's system-linked
# build lacks `multi_decompress_to_buffer`, used by io/edges.py.
RUN pip install --no-cache-dir --no-deps --force-reinstall zstandard>=0.23.0

RUN --mount=type=bind,from=ours,source=/wheels,target=/wheels \
    pip install --no-cache-dir --no-deps /wheels/*.whl

# Holds every pin against what is installed; it finds them all.
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade -r requirements.txt

COPY . /app
WORKDIR /app

# --no-deps: graph-tool/cloudvolume etc. are already in the venv. __version__ comes from
# the committed pychunkedgraph/_version.py literal (bumped by the release workflow).
RUN pip install --no-deps -e .

CMD ["/usr/bin/supervisord", "-n", "-c", "/etc/supervisor/supervisord.conf"]
