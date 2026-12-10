# syntax=docker/dockerfile:1
FROM nvcr.io/nvidia/isaac-sim:6.2.0@sha256:bcb96e0b87c28ad446a2a6a2f0fdb7d82b9867f18b96a94c796912c61f07337f

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git ffmpeg libsndfile1 vulkan-tools iproute2 \
    && rm -rf /var/lib/apt/lists/*

# Preload the pinned Kit distribution's environment shim for the editor and Lab.
RUN install -m 0755 /isaac-sim/kit/kernel/plugins/libcarb.env.shim.so /usr/local/lib/ \
    && echo /usr/local/lib/libcarb.env.shim.so >> /etc/ld.so.preload

COPY --from=ghcr.io/astral-sh/uv:0.13.5@sha256:32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff /uv /usr/local/bin/uv
ENV VIRTUAL_ENV=/env \
    UV_PROJECT_ENVIRONMENT=/env \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/env/bin:$PATH" \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,video \
    ISAAC_PATH=/isaac-sim \
    CARB_APP_PATH=/isaac-sim/kit \
    EXP_PATH=/isaac-sim/apps \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OMNI_CRASHREPORTER_ENABLED=0 \
    OMNI_CRASHREPORTER_SKIPOLDDUMPUPLOAD=1

WORKDIR /opt/nexuml
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY library/pyproject.toml library/README.md library/LICENSE ./library/
COPY scripts/sync_physical_ai.py ./scripts/
# Use the existing source-build allowlist for the robotics dependencies.
RUN /isaac-sim/kit/python/bin/python3 scripts/sync_physical_ai.py /env \
    --group isaac-image --python /isaac-sim/kit/python/bin/python3
COPY src ./src
COPY library/src ./library/src
RUN uv build --no-build --python /env/bin/python --wheel --all-packages --out-dir /tmp/workspace-wheels \
    && uv pip install --python /env/bin/python --no-deps /tmp/workspace-wheels/*.whl \
    && rm -r /tmp/workspace-wheels

COPY --chmod=755 containers/isaac/environment.sh /usr/local/bin/nexuml-isaac
# Use the vendor prebundle setup so Kit cannot shadow the selected Torch/CUDA.
RUN /usr/local/bin/nexuml-isaac python -c \
    'from isaaclab.cli.commands.install import _repoint_prebundle_packages; _repoint_prebundle_packages()'

USER isaac-sim
WORKDIR /isaac-sim
HEALTHCHECK NONE
EXPOSE 49100/tcp 47998/udp
ENTRYPOINT ["/usr/local/bin/nexuml-isaac"]
CMD ["/bin/bash"]
