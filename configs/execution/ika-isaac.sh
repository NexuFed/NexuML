#!/usr/bin/env bash
# Submit an Isaac scenario directory to the IKA Ray GPU pool.
set -euo pipefail

scenario=${1:?Usage: ika-isaac.sh SCENARIO_DIRECTORY}
[[ -f "$scenario/scenario.py" ]] || { echo "Missing $scenario/scenario.py" >&2; exit 1; }
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
job=$(mktemp -d)
trap 'rm -rf "$job"' EXIT

# Ship the scenario as the working directory, with NexuML's committed workspace alongside it.
rsync -r --exclude='.*' --exclude=__pycache__ --filter=':- .gitignore' "$scenario/" "$job/"
git -C "$root" archive --prefix=.nexuml/ HEAD -- pyproject.toml uv.lock README.md LICENSE src \
    library/pyproject.toml library/README.md library/LICENSE library/src | tar -x -C "$job"

runtime=(uv run --project .nexuml --locked --python 3.12 --extra isaac --extra ray)
ray job submit --address "${RAY_API_SERVER_ADDRESS:?Set the Ray Jobs HTTPS address}" \
    --verify "${RAY_CA_BUNDLE:?Set the Ray CA file}" --working-dir "$job" \
    --runtime-env-json "{\"py_executable\":\"${runtime[*]} python\",\"env_vars\":{\"RAY_ENABLE_UV_RUN_RUNTIME_ENV\":\"0\",\"RAY_CHDIR_TO_TRIAL_DIR\":\"0\"}}" \
    --entrypoint-resources '{"pool_gpu_workers":0.01}' -- \
    "${runtime[@]}" nexuml train --scenario-file scenario.py \
    -O execution.resources_per_worker.pool_gpu_workers=0.01 \
    -O execution.storage_path=/mnt/data/nexuml-runs
