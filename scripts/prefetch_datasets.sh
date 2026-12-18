#!/usr/bin/env bash
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPTS_DIR}/conf/cluster.conf"
source "${SCRIPTS_DIR}/lib/common.sh"

PROJECT_DIR="${HOME_PROJECT_DIR:-$(cd "${SCRIPTS_DIR}/.." && pwd)}"
CONTAINER_CMD="${CONTAINER_CMD:-$(detect_container_cmd)}"
SIF="${PROJECT_DIR}/${SUPERNODE_SIF}"

if [[ -n "${HF_CACHE_DIR:-}" ]]; then
    GRAPH_DATA_ROOT="${GRAPH_DATA_ROOT:-${HF_CACHE_DIR}/ogb}"
else
    GRAPH_DATA_ROOT="${GRAPH_DATA_ROOT:-${PROJECT_DIR}/data_graph}"
fi

mkdir -p "${GRAPH_DATA_ROOT}"
[[ -n "${HF_CACHE_DIR:-}" ]] && mkdir -p "${HF_CACHE_DIR}"

echo "[prefetch] project=${PROJECT_DIR} graph_root=${GRAPH_DATA_ROOT} hf_cache=${HF_CACHE_DIR:-<none>}"

binds=(--bind "${PROJECT_DIR}:/project" --bind "${GRAPH_DATA_ROOT}:${GRAPH_DATA_ROOT}")
envs=(--env "GRAPH_DATA_ROOT=${GRAPH_DATA_ROOT}")
if [[ -n "${HF_CACHE_DIR:-}" ]]; then
    binds+=(--bind "${HF_CACHE_DIR}:${HF_CACHE_DIR}")
    envs+=(--env "HF_HOME=${HF_CACHE_DIR}")
fi

if [[ -z "${CONTAINER_CMD}" || ! -f "${SIF}" ]]; then
    echo "[prefetch] no container image at ${SIF}, falling back to the host python" >&2
    ( cd "${PROJECT_DIR}" && GRAPH_DATA_ROOT="${GRAPH_DATA_ROOT}" python prefetch.py "$@" )
    exit $?
fi

exec "${CONTAINER_CMD}" exec \
    "${binds[@]}" \
    "${envs[@]}" \
    "${SIF}" \
    python /project/prefetch.py "$@"
