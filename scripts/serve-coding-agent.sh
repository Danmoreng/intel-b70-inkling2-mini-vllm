#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
mode=${1:-dspark}
export INKLING2_MAX_SEQS=${INKLING2_MAX_SEQS:-4}
case "$INKLING2_MAX_SEQS" in
    [1-4]) ;;
    *) echo "INKLING2_MAX_SEQS must be 1 through 4" >&2; exit 2 ;;
esac
case "$mode" in
    dspark)
        export INKLING2_VLLM_NGRAM=0
        export INKLING2_VLLM_DSPARK=1 INKLING2_EXL3_SMALL_DPAS=1 INKLING2_DRAFT_Q8_HEAD=1 INKLING2_DRAFT_REFERENCE_MATH=1
        export INKLING2_DSPARK_ADAPTIVE=${INKLING2_DSPARK_ADAPTIVE:-1}
        export INKLING2_DRAFT_MAX=${INKLING2_DRAFT_MAX:-7}
        case "$INKLING2_DRAFT_MAX" in
            [1-7]) ;;
            *) echo "INKLING2_DRAFT_MAX must be an integer from 1 to 7" >&2; exit 2 ;;
        esac
        export INKLING2_DSPARK_LONG_SPLITS=${INKLING2_DSPARK_LONG_SPLITS:-1}
        ;;
    ngram)
        export INKLING2_VLLM_DSPARK=0 INKLING2_VLLM_NGRAM=1 INKLING2_EXL3_SMALL_DPAS=1
        export INKLING2_VLLM_VERSION=${INKLING2_VLLM_VERSION:-0.34}
        ;;
    ordinary) export INKLING2_VLLM_DSPARK=0 INKLING2_VLLM_NGRAM=0 ;;
    *) echo "Usage: $0 [dspark|ngram|ordinary] [vLLM arguments...]" >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
case ${INKLING2_PREFILL_PROFILE:-reference} in
    optimized)
        if [[ $mode != ordinary ]]; then
            export INKLING2_DSPARK_VERIFY_TUNING=${INKLING2_DSPARK_VERIFY_TUNING:-1}
        fi
        export INKLING2_EXL3_PREFILL_MIN=${INKLING2_EXL3_PREFILL_MIN:-48}
        export INKLING2_ONEDNN_PREFIX_BLOCK=${INKLING2_ONEDNN_PREFIX_BLOCK:-8192}
        export INKLING2_PREFILL_BANK=${INKLING2_PREFILL_BANK:-1}
        export INKLING2_PREFILL_CONTROLLER=${INKLING2_PREFILL_CONTROLLER:-1}
        export INKLING2_PREFILL_CONTROLLER_SHARED=${INKLING2_PREFILL_CONTROLLER_SHARED:-1}
        export INKLING2_PREFILL_DENSE_BF16=${INKLING2_PREFILL_DENSE_BF16:-1}
        export INKLING2_PREFILL_DEPTH=${INKLING2_PREFILL_DEPTH:-1}
        export INKLING2_PREFILL_KV_CONV=${INKLING2_PREFILL_KV_CONV:-1}
        local_bias=table
        fused_lib=/lab/.work/build/inkling2-vllm-fused-bias.so
        if (( INKLING2_MAX_SEQS > 1 )) && [[ -s .work/build/inkling2-vllm-batch.so ]]; then
            fused_lib=/lab/.work/build/inkling2-vllm-batch.so
        fi
        if [[ ${INKLING2_LIB:-$fused_lib} == "$fused_lib" && -s "${fused_lib#/lab/}" ]]; then
            export INKLING2_LIB=$fused_lib
            local_bias=fused
        fi
        export INKLING2_PREFILL_LOCAL_BIAS=${INKLING2_PREFILL_LOCAL_BIAS:-$local_bias}
        export INKLING2_PREFILL_OUTPUT_CONV=${INKLING2_PREFILL_OUTPUT_CONV:-1}
        export INKLING2_PREFILL_PREFIX_IO=${INKLING2_PREFILL_PREFIX_IO:-1}
        export INKLING2_PREFILL_PREP=${INKLING2_PREFILL_PREP:-1}
        export INKLING2_PREFILL_TIGHT_PREFIX=${INKLING2_PREFILL_TIGHT_PREFIX:-1}
        export INKLING2_VLLM_BATCH=${INKLING2_VLLM_BATCH:-6144}
        ;;
    reference)
        export INKLING2_PREFILL_BANK=0
        export INKLING2_PREFILL_CONTROLLER=0
        export INKLING2_PREFILL_DENSE_BF16=0
        export INKLING2_PREFILL_DEPTH=0
        export INKLING2_PREFILL_KV_CONV=0
        export INKLING2_PREFILL_LOCAL_BIAS=0
        export INKLING2_PREFILL_OUTPUT_CONV=0
        export INKLING2_PREFILL_PREFIX_IO=0
        export INKLING2_PREFILL_PREP=0
        export INKLING2_PREFILL_TIGHT_PREFIX=0
        export INKLING2_EXL3_PREFILL_MIN=256 INKLING2_ONEDNN_PREFIX_BLOCK=8192
        export INKLING2_VLLM_BATCH=${INKLING2_VLLM_BATCH:-2048}
        ;;
    *) echo "INKLING2_PREFILL_PROFILE must be optimized or reference" >&2; exit 2 ;;
esac
export INKLING2_VLLM_KV_TYPE=fp8_e4m3 INKLING2_EXL3_PAIR_MAX=8
expert_lib=/lab/.work/build/inkling2-exl3-moe-mb32.so
if [[ ${INKLING2_PREFILL_PROFILE:-reference} == optimized ]]; then
    for large_prefill_lib in /lab/.work/build/inkling2-exl3-moe-mb32-64-mcg-m4.so \
                             /lab/.work/build/inkling2-exl3-moe-mb32-{64,48}.so; do
        if [[ -s "${large_prefill_lib#/lab/}" ]]; then
            expert_lib=$large_prefill_lib
            break
        fi
    done
fi
export INKLING2_EXL3_MOE_LIB=${INKLING2_EXL3_MOE_LIB:-$expert_lib}
export INKLING2_CONTROL_LIB=/lab/.work/build/inkling2-loop-control.so
export INKLING2_DECODE_GRAPH=1 INKLING2_FIXED_ROUTER=1 INKLING2_GROUP_CONTROLLERS=1 INKLING2_SYCL_ROUTER=1
export INKLING2_PAGED_XMX=1 INKLING2_LOCAL_XMX=1 INKLING2_DSPARK_BLOCK=1 INKLING2_DSPARK_GRAPH=1
export INKLING2_DSPARK_SHORTLIST=256
export INKLING2_NATIVE_DEPTH_MIX=1 INKLING2_NATIVE_MERGE=1 INKLING2_TUNE_DENSE=1
export INKLING2_DSPARK_SAMPLING=probabilistic INKLING2_DRAFT_SAMPLE_TOPK=20 INKLING2_DSPARK_VERIFICATION=block
export INKLING2_KERNEL_CACHE=1 INKLING2_REASONING_BUDGET=1
export INKLING2_QKV_LIB=/lab/.work/build/inkling2-qkv.so INKLING2_PREP_LIB=/lab/.work/build/inkling2-fused-prep.so
export INKLING2_AGENT_TOOLS=1 INKLING2_RING_PREFIX=${INKLING2_RING_PREFIX:-1}
for lib in "$INKLING2_CONTROL_LIB" "$INKLING2_EXL3_MOE_LIB" "$INKLING2_QKV_LIB" "$INKLING2_PREP_LIB"; do
    test -s "${lib#/lab/}" || { echo "Missing build artifact: ${lib#/lab/}" >&2; exit 1; }
done
exec bash scripts/serve-vllm-exl3.sh 262144 --kv-cache-memory-bytes 4311744512 "$@"
