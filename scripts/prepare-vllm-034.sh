#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

runtime=${INKLING2_RUNTIME:-sha256:131dd9e11809de2f3136547618f130ee238f0b90cd5718567bcdd0dad5360e19}
runtime_id=$(docker image inspect --format '{{.Id}}' "$runtime")
work="$PWD/.work/vllm034-runtime"
wheel=vllm-0.34.0+xpu-cp38-abi3-manylinux_2_34_x86_64.whl
release=https://wheels.vllm.ai/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
sha=3c279c7e5cf9b871ae4a7e07d2a960090f729d1a3c8850219fc302797a8eb646
requirements="$PWD/scripts/vllm-034-requirements.txt"
mkdir -p "$work"
exec 8>"$work/prepare.lock"
flock 8

receipt=$(printf '%s\n' "$runtime_id" "$sha" "$(sha256sum < "$requirements" | cut -d' ' -f1)")
if [[ -d "$work/installed" ]]; then
    if [[ $(<"$work/installed/.receipt") == "$receipt" ]]; then
        exit 0
    fi
    echo "The vLLM 0.34 overlay was prepared against another dependency set or base image." >&2
    exit 1
fi

stage=$(mktemp -d "$work/install.XXXXXX")
trap 'rm -r -- "$stage"' EXIT
if ! printf '%s  %s\n' "$sha" "$work/$wheel" | sha256sum -c --status; then
    curl -fLSs --retry 2 --retry-max-time 180 --max-time 90 "${release}/${wheel/+/%2B}" -o "$stage/$wheel"
    printf '%s  %s\n' "$sha" "$stage/$wheel" | sha256sum -c
    mv -- "$stage/$wheel" "$work/$wheel"
fi

timeout --kill-after=5s 180s docker run --rm --user "$(id -u):$(id -g)" \
    --mount "type=bind,source=$stage,target=/out" \
    --mount "type=bind,source=$requirements,target=/requirements.txt,readonly" \
    --mount "type=bind,source=$work/$wheel,target=/wheels/$wheel,readonly" \
    --entrypoint /opt/venv/bin/python "$runtime_id" -m pip install \
    --isolated --disable-pip-version-check --no-cache-dir --no-deps --only-binary=:all: \
    --target /out/site -r /requirements.txt "/wheels/$wheel"
printf '%s\n' "$receipt" > "$stage/site/.receipt"
mv -- "$stage/site" "$work/installed"
