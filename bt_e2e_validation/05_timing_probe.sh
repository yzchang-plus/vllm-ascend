#!/bin/bash
# 最小 fresh vs restore 加载耗时探针（无场景断言，只出数字）。
# 两轮启动同一模型与 checkpoint_path：第一轮全量加载+保存快照，第二轮命中快照 fast restore，
# 结束打印/追加 fresh vs restore 的 load_model 对比到 ${LOG_DIR}/load_timing_summary.md。
#
# 用法：
#   BT_START_TIMEOUT=600 MODEL=/home/cyz/weights/DeepSeek-V4.1-Flash-1017-w4a8 QUANT=none \
#       BT_DEVICES="8 9 10 11 12 13 14 15" bash 05_timing_probe.sh
# 可选：DP_SIZE（默认 8）、CKPT（默认 ${SNAPSHOT_ROOT}/timing_probe，必须为空目录）
# 退出码：0=两轮完成并输出对比，非 0=失败

set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

install_cleanup_trap
show_vllm_processes
kill_stale_vllm
# 插件未生效时直接失败，避免启动引擎后才报 CUDA / 架构错误
check_model_plugin || fail "vllm_ascend 模型注册插件未生效（原因见上方 PLUGIN MISSING 输出）"

MODEL="${MODEL:-/home/cyz/weights/DeepSeek-V4.1-Flash-1017-w4a8}"
QUANT="${QUANT:-none}"
DP_SIZE="${DP_SIZE:-8}"
CKPT="${CKPT:-${SNAPSHOT_ROOT}/timing_probe}"
LOG_PREFIX="${LOG_DIR}/05_timing"
BASE_PORT=11000

mkdir -p "$CKPT"
if find "$CKPT" -mindepth 1 -print -quit | grep -q .; then
    fail "CKPT=$CKPT 非空；请换新目录（CKPT=...）或先删除，保证第一轮为 fresh 加载"
fi

echo "=============================================="
log_info "fresh vs restore 计时探针"
log_info "模型: $MODEL  DP=$DP_SIZE"
log_info "checkpoint_path: $CKPT"
log_info "HOST_IP: $HOST_IP"
echo "=============================================="
df -h "$(dirname "$CKPT")" || true
log_info "提示：快照总量约等于 (每rank权重) × DP，写盘前确认上面空间足够"

CMD=(
    vllm serve
    --load-format bigtensorloader
    --model-loader-extra-config "{\"fast_restore\":true,\"checkpoint_path\":\"${CKPT}\",\"verify\":\"none\",\"bulk_h2d\":true}"
    --data-parallel-size "$DP_SIZE"
    --tensor-parallel-size 1
    --pipeline-parallel-size 1
    --data-parallel-rpc-port 12345
    --enable-expert-parallel
    --served-model-name dsv41
    --model "$MODEL"
    --max-model-len 1048576
    --max-num-batched-tokens 1024
    --max-num-seqs 64
    --gpu-memory-utilization 0.92
    --block-size 128
    --trust-remote-code
    --tokenizer-mode deepseek_v41
    --tool-call-parser deepseek_v41
    --enable-auto-tool-choice
    --reasoning-parser deepseek_v41
    --no-enable-prefix-caching
    --compilation-config "{\"cudagraph_mode\":\"NONE\"}"
)
if [[ "$QUANT" != "none" ]]; then
    CMD+=(--quantization "$QUANT")
fi

# ---- 第一轮：fresh 加载并保存 ----
log_info "第一轮：fresh 加载并保存快照"
start_dp_engines CMD "$LOG_PREFIX" "$DP_SIZE" "$HOST_IP" "$BASE_PORT"
FIRST_LOGS=("${ENGINE_LOGS[@]}")
if ! wait_for_dp_ports "$DP_SIZE" "$BASE_PORT"; then
    for f in "${FIRST_LOGS[@]}"; do
        show_log_excerpt "$f" "ERROR|Error|Traceback|FAILED" 3
    done
    kill_all_engines
    fail "第一轮启动失败"
fi
pass "第一轮 $DP_SIZE 个 rank 均已监听（fresh）"
record_load_timing "05 timing-probe (fresh轮)" "${FIRST_LOGS[@]}"

# 等待所有 rank 快照写完（每 rank 一次 save_snapshot disk write complete）
elapsed=0
pending=1
while (( elapsed < ${BT_SAVE_TIMEOUT:-3600} )); do
    pending=0
    for f in "${FIRST_LOGS[@]}"; do
        n=$(grep -c "save_snapshot disk write complete" "$f" 2>/dev/null || true)
        if (( n < 1 )); then
            pending=$((pending + 1))
        fi
    done
    if (( pending == 0 )); then
        break
    fi
    if (( elapsed % 60 == 0 )); then
        log_info "等待快照写完（${elapsed}s），未完成 rank 数: $pending"
    fi
    sleep 5
    elapsed=$((elapsed + 5))
done
if (( pending > 0 )); then
    for f in "${FIRST_LOGS[@]}"; do
        show_log_excerpt "$f" "snapshot|FAILED|No space" 3
    done
    kill_all_engines
    fail "快照写入超时（${elapsed}s 仍有 $pending 个 rank 未完成）"
fi
pass "全部 $DP_SIZE 个 rank 快照写完（${elapsed}s）"

kill_all_engines
ENGINE_PIDS=()
ENGINE_LOGS=()
sleep 10

# ---- 第二轮：同参数重启，应命中 fast restore ----
log_info "第二轮：同参数重启，应命中 fast restore"
start_dp_engines CMD "$LOG_PREFIX" "$DP_SIZE" "$HOST_IP" "$BASE_PORT" "_2nd"
SECOND_LOGS=("${ENGINE_LOGS[@]}")
if ! wait_for_dp_ports "$DP_SIZE" "$BASE_PORT"; then
    for f in "${SECOND_LOGS[@]}"; do
        show_log_excerpt "$f" "ERROR|Error|Traceback|FAILED" 3
    done
    kill_all_engines
    fail "第二轮启动失败"
fi
pass "第二轮 $DP_SIZE 个 rank 均已监听（restore）"

RESTORE_COUNT=$(grep -hE "restore_snapshot rank=.*mode=" "${SECOND_LOGS[@]}" 2>/dev/null | wc -l)
log_info "第二轮 restore_snapshot 完成数: $RESTORE_COUNT（预期 $DP_SIZE）"
if (( RESTORE_COUNT < DP_SIZE )); then
    for f in "${SECOND_LOGS[@]}"; do
        show_log_excerpt "$f" "snapshot|restore|FAILED" 3
    done
    kill_all_engines
    fail "第二轮未命中快照（restore=$RESTORE_COUNT/$DP_SIZE），fresh vs restore 对比无效"
fi
pass "第二轮全部命中 fast restore"

record_load_timing "05 timing-probe (restore轮)" "${SECOND_LOGS[@]}"
compare_load_timing "05 timing-probe rank0 load_model" "${FIRST_LOGS[0]}" "${SECOND_LOGS[0]}"

kill_all_engines
echo ""
echo "=============================================="
pass "fresh vs restore 计时完成，结果见 ${LOG_DIR}/load_timing_summary.md"
log_info "如需释放空间：rm -rf $CKPT"
echo "=============================================="
