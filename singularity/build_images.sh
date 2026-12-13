#!/usr/bin/env bash
# Build the Flower/EnerFL singularity images for a chosen compute backend.
#
# The .def files are backend-agnostic: the torch wheel index and the
# quantization install step are injected as build args, so this script is the
# single place that holds the version pins.
#
# Requires Apptainer >= 1.2 or SingularityCE >= 3.11 (build-arg templating).
set -euo pipefail

# Version pins (single source of truth)
CPU_TORCH_INDEX="https://download.pytorch.org/whl/cpu"
CUDA_TORCH_INDEX="https://download.pytorch.org/whl/cu124"
ROCM_TORCH_INDEX="https://download.pytorch.org/whl/rocm7.0"
# bitsandbytes ROCm preview wheel (continuous-release_main). Update from:
# https://github.com/bitsandbytes-foundation/bitsandbytes/releases/tag/continuous-release_main
BNB_ROCM_WHEEL="https://github.com/bitsandbytes-foundation/bitsandbytes/releases/download/continuous-release_main/bitsandbytes-1.33.7.preview-py3-none-manylinux_2_24_x86_64.whl"

backend="cpu"
images=()
container_cmd=""

usage() {
    cat <<'EOF'
Usage: build_images.sh [--backend cpu|cuda|rocm] [--image supernode|superlink] [--cmd TOOL]

  --backend   Compute backend for torch and quantization (default: cpu)
                cpu   torch cpu wheel, no quantization backend
                cuda  torch cu124 wheel + bitsandbytes (NVIDIA)
                rocm  torch rocm7.0 wheel + bitsandbytes rocm preview (AMD, Frontier)
  --image     Build only this image, repeatable (default: supernode and superlink)
  --cmd       Container tool (default: autodetect apptainer, then singularity)
  -h, --help  Show this help

Run from the directory holding the .def files (singularity/).
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend) backend="$2"; shift 2 ;;
        --image) images+=("$2"); shift 2 ;;
        --cmd) container_cmd="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ ${#images[@]} -eq 0 ]]; then
    images=(supernode superlink)
fi

case "$backend" in
    cpu)
        torch_index="$CPU_TORCH_INDEX"
        quant_install="true"
        ;;
    cuda)
        torch_index="$CUDA_TORCH_INDEX"
        quant_install="pip install --no-cache-dir bitsandbytes"
        ;;
    rocm)
        torch_index="$ROCM_TORCH_INDEX"
        # --no-deps keeps the rocm torch wheel. Without it pip pulls the wheel's
        # unpinned torch dependency from PyPI and replaces torch with a cuda build.
        quant_install="pip install --no-cache-dir --no-deps ${BNB_ROCM_WHEEL}"
        ;;
    *)
        echo "unknown backend: $backend (use cpu, cuda or rocm)" >&2
        exit 1
        ;;
esac

if [[ -z "$container_cmd" ]]; then
    if command -v apptainer >/dev/null 2>&1; then
        container_cmd="apptainer"
    elif command -v singularity >/dev/null 2>&1; then
        container_cmd="singularity"
    else
        echo "neither apptainer nor singularity found on PATH" >&2
        exit 1
    fi
fi

for image in "${images[@]}"; do
    def="${image}.def"
    sif="${image}.sif"
    if [[ ! -f "$def" ]]; then
        echo "missing definition file: $def (run from the singularity/ directory)" >&2
        exit 1
    fi
    echo "building ${sif} (backend=${backend}) with ${container_cmd}"
    "$container_cmd" build --fakeroot \
        --build-arg "TORCH_INDEX=${torch_index}" \
        --build-arg "QUANT_INSTALL=${quant_install}" \
        "$sif" "$def"
done
