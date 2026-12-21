#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/conf/experiments.conf"

JOB_FILE="${SCRIPT_DIR}/job_list.txt"
: > "${JOB_FILE}"

for c in ${CLIENTS_COUNT}; do
    if (( c < 1 )); then
        echo "ERROR: CLIENTS_COUNT must contain only positive integers (got ${c})." >&2
        exit 1
    fi
done

for rep in $(seq 1 "${REPETITIONS}"); do
    for c_count in ${CLIENTS_COUNT}; do
        for combo in ${COMBOS}; do
            model="${combo%%=*}"
            datasets_csv="${combo#*=}"
            algos="${ALGORITHMS}"
            for llm_model in ${LLM_MODELS:-}; do
                if [[ "${model}" == "${llm_model}" ]]; then
                    algos="${LLM_ALGORITHMS}"
                    break
                fi
            done
            IFS=',' read -ra datasets <<< "${datasets_csv}"
            for dataset_raw in "${datasets[@]}"; do
                dataset="${dataset_raw//_/ }"
                for algo in ${algos}; do
                    printf '%s|%s|%s|%s|%s\n' \
                        "${dataset}" "${algo}" "${model}" "${c_count}" "${rep}" \
                        >> "${JOB_FILE}"
                done
            done
        done
    done
done

total=$(wc -l < "${JOB_FILE}" | tr -d ' ')
echo "Generated ${total} job(s) in ${JOB_FILE}"

echo ""
echo "Breakdown by (model, dataset):"
awk -F'|' '
    { jobs[$3"|"$1]++; algo[$3"|"$1"|"$2]=1 }
    END {
        for (k in algo) { split(k, p, "|"); n[p[1]"|"p[2]]++ }
        for (g in jobs) {
            split(g, p, "|")
            printf "  %-16s %-30s %d job(s), %d algo(s)\n", p[1], p[2], jobs[g], n[g]
        }
    }' "${JOB_FILE}" | sort
