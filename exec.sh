#!/bin/bash
# file: exec.sh | role: orchestrates exp scripts via CLI | why: single entrypoint for preprocessing/training/predicting

set -euo pipefail

cd "$(dirname "$0")"
. ./main.conf

usage() {
    cat <<'USAGE'
Usage: ./exec.sh {preprocessor|train|predict|all}
  preprocessor : Perform preprocessing steps
  train        : Run the training process
  predict      : Run the prediction process
  all          : Execute preprocess, train, and predict in sequence
USAGE
}

run_stage() {
    local stage="$1"
    local script_path="${EXPERIMENT_DIR}/${EXPERIMENT}/${stage}.py"
    if [ ! -f "${script_path}" ]; then
        error "Stage '${stage}' not found at ${script_path}"
        exit 1
    fi
    exec "${PYTHON_BIN} ${script_path} \
        --config ${EXPERIMENT_DIR}/${EXPERIMENT}/config.yaml \
        -i ${INPUT_DIR} \
        -o ${OUTPUT_DIR}"
}

if [ $# -ne 1 ]; then
    usage
    exit 1
fi

if [ -z "${EXPERIMENT}" ]; then
    error '${EXPERIMENT} is not set'
    exit 1
fi

mkdir -p "${INPUT_DIR}" "${OUTPUT_DIR}" "${LOG_DIR}"

{
info "Start $(basename "$0")"
info "Experiment: ${EXPERIMENT}"
info "Input dir: ${INPUT_DIR}"
info "Output dir: ${OUTPUT_DIR}"

case "$1" in
    preprocessor|train|predict)
        run_stage "$1"
        ;;
    all)
        for stage in preprocessor train predict; do
            run_stage "${stage}"
        done
        ;;
    *)
        usage
        exit 1
        ;;
esac

info "End $(basename "$0")"
} 2>&1 | tee -a "${LOG_DIR}/exec_${1}_${EXPERIMENT}_$(date +"%Y%m%d_%H%M%S").log"
