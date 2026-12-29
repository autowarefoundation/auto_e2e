#!/bin/bash
# Drive a NuRec scene in AlpaSim with the policy that also drives CARLA
# (Model/plugins/carla_driver), from nothing to metrics and a video. Whatever
# is missing is set up first: AlpaSim at the pinned commit, the checkpoint and
# the driver image. Later runs reuse them.
#
#   export HF_TOKEN=<token with access to the NuRec dataset>
#   bash experiment/closed-loop/run_policy.sh --mock   # plumbing only, no model
#   bash experiment/closed-loop/run_policy.sh          # nuPlan Epoch 5
#
# Other arguments go to alpasim_wizard, e.g. wizard.run_method=NONE to write the
# run's configs without starting it. Environment: SCENES (comma-separated),
# RUNS_ROOT, RUN_NAME, ALPASIM_ROOT.
#
# This is the gRPC path: AlpaSim needs no patch, and the model gets no HD map.
# setup_alpasim.sh and run_scenes.sh run the in-process plugin, which does.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../.." && pwd)"
# shellcheck source=config.env
source "${HERE}/config.env"
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"

CARLA_DRIVER_INTERFACE=carla-driver-interface==2.12.0
IMAGE=autoe2e-driver:latest
CHECKPOINT_URL=https://huggingface.co/AutowareFoundation/auto_e2e/resolve/main/models/nuplan-epoch-5/checkpoint.pt
CHECKPOINT_FILE="${ALPASIM_ROOT}/data/drivers/autoe2e/checkpoint.pt"
MODEL_IN_IMAGE=/opt/autoe2e/Model

NAME=nuplan
CHECKPOINT=/mnt/drivers/autoe2e/checkpoint.pt
case "${1:-}" in
    --mock) NAME=mock; CHECKPOINT=MOCK; shift ;;
    -h | --help) sed -n '2,/^set /{/^set /d;s/^# \{0,1\}//;p}' "${BASH_SOURCE[0]}"; exit ;;
esac

die() { echo "error: $*" >&2; exit 1; }
for tool in docker uv cargo git curl; do
    command -v "${tool}" >/dev/null || die "${tool} is not installed"
done
docker info >/dev/null 2>&1 || die "docker does not run; is the daemon up, and are you in its group?"

HF_TOKEN_FILE="${HF_TOKEN_FILE:-${HOME}/.config/closed-loop/hf_token}"
if [[ -z "${HF_TOKEN:-}" && -f "${HF_TOKEN_FILE}" ]]; then
    HF_TOKEN="$(cat "${HF_TOKEN_FILE}")"
fi
export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN or write it to ${HF_TOKEN_FILE}}"

# AlpaSim. A checkout that is already there is used as it is.
if [[ ! -d "${ALPASIM_ROOT}/.git" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone "${ALPASIM_REPO}" "${ALPASIM_ROOT}"
    git -C "${ALPASIM_ROOT}" checkout --quiet "${ALPASIM_COMMIT}"
fi
[[ "$(git -C "${ALPASIM_ROOT}" rev-parse HEAD)" == "${ALPASIM_COMMIT}" ]] ||
    echo "warning: ${ALPASIM_ROOT} is not at the tested commit ${ALPASIM_COMMIT:0:12}" >&2
if [[ ! -x "${ALPASIM_ROOT}/.venv/bin/alpasim_wizard" ]]; then
    # The script must be sourced, and reads unset variables.
    (cd "${ALPASIM_ROOT}" && set +eu && source ./setup_local_env.sh)
fi

if [[ "${CHECKPOINT}" != MOCK ]]; then
    if [[ ! -f "${CHECKPOINT_FILE}" ]]; then
        mkdir -p "$(dirname "${CHECKPOINT_FILE}")"
        curl -fL --retry 3 -o "${CHECKPOINT_FILE}.part" "${CHECKPOINT_URL}"
        mv "${CHECKPOINT_FILE}.part" "${CHECKPOINT_FILE}"
    fi
    echo "${CHECKPOINT_SHA256}  ${CHECKPOINT_FILE}" | sha256sum --check --status ||
        die "${CHECKPOINT_FILE} is not the pinned checkpoint (${CHECKPOINT_SHA256:0:12}); move it away to download that one"
fi

# The driver image. Docker's cache makes this quick once it is built.
pin() { grep -E "^$1==" "${REPO_ROOT}/requirements.txt"; }
# torchvision is not pinned there: 0.22.1 is the release for torch 2.7.1.
install=()
for package in "$(pin torch)" torchvision==0.22.1 "$(pin timm)" "$(pin numpy)" "$(pin scipy)" "$(pin pillow)"; do
    install+=(--install "${package}")
done
uvx "${CARLA_DRIVER_INTERFACE}" alpasim build-image --tag "${IMAGE}" "${install[@]}" \
    --policy acs_autoe2e.policy:AutoE2EPolicy --no-check-policy

RUNS_ROOT="${RUNS_ROOT:-${HOME}/closed-loop-runs}"
LOG_DIR="${RUNS_ROOT}/${RUN_NAME:-$(date -u +%Y%m%dT%H%M%SZ)-policy-${NAME}}"
mkdir -p "${LOG_DIR}/conf"
docker run --rm --user "$(id -u):$(id -g)" \
    -v "${REPO_ROOT}/Model:${MODEL_IN_IMAGE}:ro" -v "${LOG_DIR}/conf:/out" "${IMAGE}" \
    python "${MODEL_IN_IMAGE}/plugins/carla_driver/tools/driver_preset.py" \
    alpasim nuplan_nurec --name "autoe2e_${NAME}" --checkpoint "${CHECKPOINT}" \
    --image "${IMAGE}" --model-root "${REPO_ROOT}/Model" --out-dir /out

cd "${ALPASIM_ROOT}"
uv run alpasim_wizard deploy=local "topology=${TOPOLOGY}" "driver=autoe2e_${NAME}" \
    "hydra.searchpath=[file://${LOG_DIR}/conf]" \
    "scenes.scene_ids=[${SCENES:-clipgt-01d503d4-449b-46fc-8d78-9085e70d3554}]" \
    "wizard.log_dir=${LOG_DIR}" "$@"

echo "Log directory: ${LOG_DIR}"
