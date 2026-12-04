# The task image of a closed-loop CARLA batch: a CARLA server, the
# autoware_carla_scenario client, and the AutoE2E policy, all in one container.
#
# One container rather than a pod of two, because all three want the task's single
# GPU: CARLA renders through Vulkan, the policy runs the model, and a GPU cannot be
# requested by two containers of one pod without time-slicing or MIG. The task
# (Platform/pipelines/carla_scenario.py run_task) starts the policy, and ACS's worker
# starts and stops the CARLA.
#
# linux/amd64 only: CARLA ships for x86_64 alone.
#
#   docker buildx build --platform linux/amd64 \
#     --build-arg CARLA_VERSION=0.10.0 \
#     -f Platform/docker/carla-scenario/Dockerfile \
#     -t $ECR_PREFIX/auto-e2e/carla-scenario:latest .
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ARG CARLA_VERSION=0.10.0
ARG CARLA_URL=https://tiny.carla.org/carla-${CARLA_VERSION}-linux
ENV CARLA_VERSION=${CARLA_VERSION}
ENV CARLA_ROOT=/opt/carla
ENV CARLA_EXECUTABLE=/opt/carla/CarlaUnreal.sh
# CARLA renders off-screen: the driver has to expose everything Vulkan needs, and
# nothing must try to open a display.
ENV NVIDIA_DRIVER_CAPABILITIES=all
ENV NVIDIA_VISIBLE_DEVICES=all
ENV PYTHONUNBUFFERED=1

WORKDIR /workspace

# libvulkan1 and the ICD are what CARLA renders through; xdg-user-dirs and
# libsdl2 are what the Unreal binary expects to find.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgl1 \
        libsdl2-2.0-0 \
        libvulkan1 \
        libxext6 \
        mesa-vulkan-drivers \
        vulkan-tools \
        xdg-user-dirs \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /usr/share/vulkan/icd.d \
    && printf '%s\n' \
        '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}' \
        > /usr/share/vulkan/icd.d/nvidia_icd.json

RUN mkdir -p ${CARLA_ROOT} \
    && curl -fsSL "${CARLA_URL}" -o /tmp/carla.tar.gz \
    && tar -xzf /tmp/carla.tar.gz -C ${CARLA_ROOT} --strip-components=1 \
    && rm /tmp/carla.tar.gz \
    && test -x ${CARLA_EXECUTABLE}

COPY Model/ /workspace/Model/
COPY Platform/pipelines/ /workspace/Platform/pipelines/
COPY experiment/closed-loop-carla/ /workspace/experiment/closed-loop-carla/

# The scenario runner, from the lock rather than from its lower bound: a closed-loop
# result is comparable only against a run of the same ACS, and
# experiment/closed-loop-carla/uv.lock already resolves one
# (autoware-carla-scenario 28.3.3, carla-driver-interface 2.5.0). Exporting it keeps
# the image on exactly those versions and fails the build if the lock is stale.
COPY --from=ghcr.io/astral-sh/uv:0.9.7 /uv /usr/local/bin/uv
RUN uv export --frozen --no-dev --no-emit-project --no-hashes \
        --directory /workspace/experiment/closed-loop-carla \
        -o /workspace/acs-requirements.txt \
    && pip install --no-cache-dir -r /workspace/acs-requirements.txt

# The ACS presets that register driver=autoe2e_nuplan and its Cosmos3 variants.
RUN pip install --no-cache-dir --no-deps /workspace/experiment/closed-loop-carla

# What the policy needs on top. simple-lanelet2 is not here: the scenario side
# already depends on it, so the lock pins the version that reads an ACS Lanelet2 map
# in its local frame (parser="autoware_osm_handler", simple-lanelet2 1.4), and the
# export above installs exactly that.
RUN pip install --no-cache-dir \
    timm==1.0.27 \
    mlflow-skinny==3.13.0 \
    flytekit==1.16.24 \
    kubernetes==34.1.0 \
    boto3==1.43.0 \
    scipy==1.15.3 \
    pillow==11.1.0 \
    PyYAML==6.0.3

# The policy imports the AutoE2E model code and the CARLA plugin as top-level packages.
ENV AUTOE2E_MODEL_ROOT=/workspace/Model
ENV PYTHONPATH=/workspace/Model:/workspace/Model/plugins/carla_driver:/workspace

# `uv export --frozen` already fails when the lock does not match its pyproject, and
# pip installed exactly what it exported; this is the smoke test on top of that.
# /workspace/acs-requirements.txt stays in the image as the record of what it holds.
RUN python -c "import acs_autoe2e.policy; import lanelet2.io; print('policy and lanelet2 import')" \
    && scenario --help > /dev/null \
    && scenario-flyte --help > /dev/null

