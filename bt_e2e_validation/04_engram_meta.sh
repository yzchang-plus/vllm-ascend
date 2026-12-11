#!/bin/bash
# Engram + BigTensorLoader：meta 占位表保存过滤与二次启动恢复
# 复现测试人员的 DSV4.1 DP8 decode 参数，自动启动 rank 0..7。
#
# 用法：
#   bash 04_engram_meta.sh
#   HOST_IP=192.168.6.50 ENGRAM_CKPT=/mnt/share/l00943473/dsv4.1-flash_weight_snapshot/decode_meta_skip \
#       bash 04_engram_meta.sh
#
# ENGRAM_CKPT 必须为空或不存在。脚本依次验证 fresh 保存和二次 restore。

set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

install_cleanup_trap
show_vllm_processes
kill_stale_vllm
check_installation
# 插件未生效时直接失败，避免启动引擎后才报 CUDA / 架构错误
check_model_plugin || fail "vllm_ascend 模型注册插件未生效（原因见上方 PLUGIN MISSING 输出）"

MODEL="${MODEL:-/mnt/share/weight/DeepSeek-V4.1-Flash}"
QUANT="${QUANT:-deepseek_v4_fp8}"
ENGRAM_CKPT="${ENGRAM_CKPT:-${SNAPSHOT_ROOT}/engram_meta}"
DP_SIZE=8
# A5 原始配置为 4（MXFP）；A3 当前算子仅支持 0/2，验证时显式传 0。
COMBINE_QUANT_MODE="${COMBINE_QUANT_MODE:-4}"
BASE_PORT=10000
LOG_PREFIX="${LOG_DIR}/04_engram"
mkdir -p "$ENGRAM_CKPT"

if find "$ENGRAM_CKPT" -mindepth 1 -print -quit | grep -q .; then
    fail "ENGRAM_CKPT=$ENGRAM_CKPT 非空；请换一个新目录，避免把旧快照当作本次 fresh 保存结果"
fi

echo "=============================================="
log_info "Engram meta 快照验证"
log_info "模型: $MODEL"
log_info "checkpoint_path: $ENGRAM_CKPT"
log_info "HOST_IP: $HOST_IP"
echo "=============================================="

CMD=(
    vllm serve
    --load-format bigtensorloader
    --model-loader-extra-config "{\"fast_restore\":true,\"checkpoint_path\":\"${ENGRAM_CKPT}\",\"verify\":\"none\",\"bulk_h2d\":true}"
    --data-parallel-size "$DP_SIZE"
    --tensor-parallel-size 1
    --pipeline-parallel-size 1
    --data-parallel-rpc-port 9000
    --served-model-name dsv41
    --model "$MODEL"
    --enable-expert-parallel
    --max-model-len 1048576
    --max-num-batched-tokens 1024
    --max-num-seqs 64
    --gpu-memory-utilization 0.92
    --block-size 128
    --enable-prefix-caching
    --trust-remote-code
    --tokenizer-mode deepseek_v41
    --tool-call-parser deepseek_v41
    --enable-auto-tool-choice
    --reasoning-parser deepseek_v41
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}'
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
    --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":false}'
    --additional-config "{\"enable_cpu_binding\":true,\"multistream_engram_overlap\":true,\"multistream_overlap_shared_expert\":true,\"multistream_dsv4_dsa_overlap\":true,\"combine_quant_mode\":${COMBINE_QUANT_MODE},\"scheduler_config\":{\"recompute_scheduler_enable\":true}}"
    --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail","engine_id":"1","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeHybridConnector","kv_role":"kv_consumer","kv_port":"27010","kv_connector_extra_config":{"prefill":{"dp_size":8,"tp_size":1,"pp_size":1},"decode":{"dp_size":8,"tp_size":1,"pp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"1","use_layerwise":false}}]}}'
    --enable-scale-out
    --disable-access-log-for-endpoints /health,/metrics,/snapshot/health,/v1/fault_tolerance/status
    --cp-kv-cache-interleave-size 1
)
if [[ "$QUANT" != "none" ]]; then
    CMD+=(--quantization "$QUANT")
fi

wait_for_save_completion() {
    local timeout="${BT_SAVE_TIMEOUT:-3600}"
    local elapsed=0
    local pending=()
    local f count
    while ((elapsed < timeout)); do
        pending=()
        for f in "${FIRST_LOGS[@]}"; do
            count=$(grep -cE "save_snapshot disk write complete" "$f" 2>/dev/null || true)
            if ((count < 2)); then
                pending+=("$f")
            fi
        done
        if ((${#pending[@]} == 0)); then
            pass "8 个 rank 的 target/drafter 快照均已写完"
            return 0
        fi
        if ((elapsed % 60 == 0)); then
            log_info "等待快照写完（${elapsed}s/${timeout}s），未完成日志: ${pending[*]}"
        fi
        sleep 5
        elapsed=$((elapsed + 5))
    done
    return 1
}

check_inference() {
    local label="$1"
    local response
    response=$(curl -sf --noproxy '*' -X POST "http://${HOST_IP}:${BASE_PORT}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"model":"dsv41","messages":[{"role":"user","content":"Say hi in one word."}],"max_tokens":8}' \
        2>&1 || echo "CURL_FAILED")
    if echo "$response" | grep -qE '"content"|"choices"'; then
        pass "$label 推理请求成功"
        return 0
    fi
    log_error "$label 推理请求失败: $response"
    return 1
}

log_info "第一轮：fresh 加载并保存"
start_dp_engines CMD "$LOG_PREFIX" "$DP_SIZE" "$HOST_IP" "$BASE_PORT"
FIRST_LOGS=("${ENGINE_LOGS[@]}")
if ! wait_for_dp_ports "$DP_SIZE" "$BASE_PORT"; then
    for f in "${FIRST_LOGS[@]}"; do
        show_log_excerpt "$f" "ERROR|Error|Traceback|FAILED|OutOfMemory" 3
    done
    fail "fresh 启动失败"
fi

if ! wait_for_save_completion; then
    for f in "${FIRST_LOGS[@]}"; do
        show_log_excerpt "$f" "snapshot|Traceback|FAILED|OutOfMemory" 3
    done
    fail "快照保存超时"
fi

if ! grep -qE "skipped meta-device placeholders" "${FIRST_LOGS[@]}"; then
    fail "日志未出现 skipped meta-device placeholders，meta 过滤未生效"
fi
pass "日志确认已跳过 meta-device placeholders"

python - "$ENGRAM_CKPT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
manifests = sorted(root.glob("*/*.json"))
if not manifests:
    raise SystemExit("FAIL: 未找到 snapshot manifest")
errors = []
total = 0
for path in manifests:
    with path.open(encoding="utf-8") as f:
        tensors = json.load(f).get("tensors", {})
    total += len(tensors)
    for name, entry in tensors.items():
        device = entry.get("device")
        if device == "meta":
            errors.append(f"{path}: {name}: device=meta")
        elif device not in {"cpu", "npu"}:
            errors.append(f"{path}: {name}: invalid/missing device={device!r}")
    print(f"manifest {path}: tensors={len(tensors)} device-check=done")
if errors:
    print("\n".join(errors[:50]), file=sys.stderr)
    raise SystemExit(f"FAIL: {len(errors)} 个 manifest 条目 device 异常")
print(f"PASS: {len(manifests)} 个 manifest、{total} 个张量条目均无 meta，device 均为 cpu/npu")
PY
if (($? != 0)); then
    fail "manifest device 校验失败"
fi

dump_snapshot_tree "$ENGRAM_CKPT" "fresh 保存后的快照"
if ! check_inference "fresh"; then
    fail "fresh 启动后的 engram 推理验证失败"
fi
record_load_timing "04 engram (fresh轮)" "${FIRST_LOGS[0]}"

log_info "关闭第一轮引擎，准备二次 restore"
kill_all_engines
ENGINE_PIDS=()
ENGINE_LOGS=()
sleep 10

log_info "第二轮：使用同一目录和参数恢复"
start_dp_engines CMD "$LOG_PREFIX" "$DP_SIZE" "$HOST_IP" "$BASE_PORT" "_2nd"
SECOND_LOGS=("${ENGINE_LOGS[@]}")
if ! wait_for_dp_ports "$DP_SIZE" "$BASE_PORT"; then
    for f in "${SECOND_LOGS[@]}"; do
        show_log_excerpt "$f" "ERROR|Error|Traceback|FAILED|OutOfMemory" 3
    done
    fail "二次 restore 启动失败"
fi

RESTORE_COUNT=$(grep -hE "restore_snapshot rank=.*mode=" "${SECOND_LOGS[@]}" 2>/dev/null | wc -l)
log_info "第二次启动 restore_snapshot 完成数: $RESTORE_COUNT"
if ((RESTORE_COUNT < 16)); then
    for f in "${SECOND_LOGS[@]}"; do
        show_log_excerpt "$f" "snapshot|restore|FAILED|OutOfMemory" 3
    done
    fail "预期 8 rank × target/drafter 共 16 次 restore，实际 $RESTORE_COUNT"
fi

if grep -qE "snapshot restore failed|model params not in snapshot|OutOfMemoryError|Tried to allocate" "${SECOND_LOGS[@]}"; then
    for f in "${SECOND_LOGS[@]}"; do
        show_log_excerpt "$f" "snapshot restore failed|model params not in snapshot|OutOfMemoryError|Tried to allocate" 4
    done
    fail "二次启动出现 restore 回退、覆盖校验异常或 OOM"
fi
pass "16 次 restore 全部完成，无回退、覆盖校验异常或 OOM"
record_load_timing "04 engram (restore轮)" "${SECOND_LOGS[0]}"
compare_load_timing "04 engram rank0 load_model" "${FIRST_LOGS[0]}" "${SECOND_LOGS[0]}"

if ! check_inference "restore"; then
    fail "restore 后的 engram 推理验证失败"
fi

kill_all_engines
pass "Engram meta 保存过滤与二次 restore 验证通过"
