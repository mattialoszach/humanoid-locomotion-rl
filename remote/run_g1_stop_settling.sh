#!/usr/bin/env bash
set -Eeuo pipefail

mode=${1:-}
if [[ $# != 3 || ( $mode != --preflight && $mode != --train ) ]]; then
    printf 'Usage: bash %s [--preflight|--train] UNITREE_CHECKOUT LINUX_PYTHON\n' "$0" >&2
    exit 2
fi

job=$(cd "$(dirname -- "$0")/.." && pwd)
checkout=$(cd "$2" && pwd)
python=$(cd "$(dirname -- "$3")" && pwd)/$(basename -- "$3")
arms=(stop-control stop-settling)
parent=logs/rsl_rl/g1_velocity/2026-11-27_14-58-21_g1-m5-fast-forward-control/model_6280.pt
export PYTHONPATH="$checkout" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=''
unset MUJOCO_GL PYOPENGL_PLATFORM

"$python" -c 'import platform, sys
if (sys.platform, platform.machine(), sys.version_info[:2]) != ("linux", "x86_64", (3, 11)):
    sys.exit("Use the locked x86-64 Linux Python 3.11 environment.")'
(cd "$job" && sha256sum -c launch.SHA256SUMS)
cd "$checkout"

preflight() {
    uv pip check --python "$python"
    diff -u "$job/pip-freeze-locked.txt" <(uv pip freeze --python "$python" --exclude-editable)
    "$python" -u "$job/remote/check_g1_stop_settling.py" "$job/parent.pt" "$job/m5-baseline" "$1"
    (cd "$1" && sha256sum -c "$job/planned.SHA256SUMS")
}

if [[ $mode == --preflight ]]; then
    preflight "$job/linux-config-check"
    exit 0
fi

result="$job/result"
mkdir "$result"
trap 'code=$?; printf "%s\n" "$code" > "$job/exit-code"; date -u +%FT%TZ > "$job/ended-at"' EXIT
date -u +%FT%TZ > "$job/started-at"
printf 'cpu-preflight\n' > "$job/stage"
preflight "$result/preflight" > "$result/preflight.log" 2>&1
cp LICENCE /etc/os-release "$result/"
cp -r "$job/remote" "$result/"
cp "$job"/{project-revision.txt,launch.SHA256SUMS,planned.SHA256SUMS,pip-freeze-locked.txt} "$result/"
git rev-parse HEAD > "$result/unitree-revision.txt"

printf 'cuda-preflight\n' > "$job/stage"
gpu=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader)
active_jobs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
test "$gpu" = 'NVIDIA RTX PRO 4500 Blackwell, 12.0'
test -z "$active_jobs"
nvidia-smi -q > "$result/gpu.txt"
export CUDA_VISIBLE_DEVICES=0
timeout -k 15s 2m "$python" -u "$job/remote/check_cuda.py" > "$result/cuda-check.log" 2>&1

if [[ ! -e $parent ]]; then
    mkdir -p "$(dirname -- "$parent")"
    cp -n "$job/parent.pt" "$parent"
fi
cmp "$job/parent.pt" "$parent"

for arm in "${arms[@]}"; do
    printf '%s\n' "$arm" > "$job/stage"
    arm_result="$result/$arm"
    mkdir "$arm_result"
    date -u +%FT%TZ > "$arm_result/start.utc"
    timeout -k 15s 6m "$python" -u "$job/remote/train_g1_curriculum.py" "$arm" "g1-m6-$arm" \
        > "$arm_result/training.log" 2>&1
    date -u +%FT%TZ > "$arm_result/end.utc"
    grep -F '[INFO] Restored adaptive learning rate 7.59375e-05 from checkpoint.' "$arm_result/training.log"
    mapfile -t runs < <(find logs/rsl_rl/g1_velocity -mindepth 1 -maxdepth 1 -type d -name "*_g1-m6-$arm")
    test "${#runs[@]}" -eq 1
    run=${runs[0]}
    for iteration in 6280 6290 6300 6310 6320 6330 6340 6350 6354; do
        test -s "$run/model_$iteration.pt"
    done
    models=("$run"/model_*.pt)
    test "${#models[@]}" -eq 9
    test -s "$run/policy.onnx"
    printf '%s\n' "$run" > "$arm_result/source-run.txt"
    cp -r "$run/params" "$arm_result/"
    cp "${models[@]}" "$run"/events.out.tfevents.* "$run/policy.onnx" "$arm_result/"
    find "$run" -maxdepth 1 -name '*.onnx.data' -exec cp -t "$arm_result/" {} +
done

printf 'packaging\n' > "$job/stage"
(cd "$result" && find . -type f -print0 | sort -z | xargs -0 sha256sum > "$job/result.SHA256SUMS")
cp "$job/result.SHA256SUMS" "$result/SHA256SUMS"
(cd "$result" && sha256sum -c SHA256SUMS) > "$job/archive-validation.log"
tar -czf "$job/result.tar.gz.partial" -C "$job" result
mv "$job/result.tar.gz.partial" "$job/result.tar.gz"
(cd "$job" && sha256sum result.tar.gz > archive.SHA256SUMS)
printf 'finished\n' > "$job/stage"
