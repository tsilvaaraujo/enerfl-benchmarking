#!/usr/bin/env bash
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPTS_DIR}/conf/cluster.conf"

STATE_DIR="${HOME_PROJECT_DIR}/state"
task_id="${SLURM_ARRAY_TASK_ID:?array_task.sh runs only as a Slurm array task}"
ENV_FILE="${STATE_DIR}/array_run_${task_id}.env"

[[ -f "${ENV_FILE}" ]] || { echo "ERROR: missing ${ENV_FILE} for array task ${task_id}." >&2; exit 1; }

exec bash "${SCRIPTS_DIR}/job.sh" "${ENV_FILE}"
