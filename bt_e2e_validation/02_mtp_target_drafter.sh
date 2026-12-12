#!/bin/bash
# 问题 4：投机推理 target/drafter 同进程同 rank 写入冲突
# 验证：单进程启用 --speculative-config，target 和 drafter 共用同一个 checkpoint_path，
#       指纹应自动按 model_role 区分目录，避免 drafter 覆盖 target。
#
# 用法：bash 02_mtp_target_drafter.sh
#   小模型快速通道（推荐先跑）：MODEL_FAMILY=qwen3 + 本地 Qwen3-8B/DFlash draft，
#     2 张卡跑完 fresh/restore 两轮，快速验证 draft 经 loader 的快照保存与二次恢复。
#     注意：DFlash draft 是独立权重目录，指纹天然按 model 路径区分；同 checkpoint 内嵌
#     draft 的 model_role 冲突场景（修复本意）仍需 MODEL_FAMILY=v41 验证。
# 退出码：0=PASS，非 0=FAIL

set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

# 安装退出/中断兜底清理，并清理上次运行残留的引擎
install_cleanup_trap
show_vllm_processes
kill_stale_vllm
# 插件未生效时直接失败，避免启动引擎后才报 CUDA / 架构错误
check_model_plugin || fail "vllm_ascend 模型注册插件未生效（原因见上方 PLUGIN MISSING 输出）"

SHARED_CKPT="${SNAPSHOT_ROOT}/mtp_shared"
mkdir -p "$SHARED_CKPT"
MODEL="${MODEL:-/mnt/share/weight/DeepSeek-V4-Flash-0731-w4a4c8-new}"
# 模型族相关参数：默认沿用测试人员 DSV4-Flash 原始值；A3 上换 V4.1 权重时设 MODEL_FAMILY=v41
# （V4.1 参照 04 脚本已验证的参数：tokenizer/parser=deepseek_v41、block-size=128、不启用 kv fp8）
MODEL_FAMILY="${MODEL_FAMILY:-v4}"
if [[ "$MODEL_FAMILY" == "v41" ]]; then
    TOKENIZER_MODE="deepseek_v41"
    PARSER="deepseek_v41"
    BLOCK_SIZE="128"
    DEFAULT_KV_FLAGS=""
    # V4.1 官方部署配置：engram 表放主机内存。A3 上 24 个 engram head 无法均分到 8 个 rank，
    # 留在设备侧每卡约占 11.5GB，叠加 dspark draft 权重后显存放不下 KV cache。
    DEFAULT_ENGRAM_FLAGS='--engram-config {"cpu_offload":true,"dp_shared_memory":true}'
    DEFAULT_MAX_TOKENS="432"
    DEFAULT_GPU_UTIL="0.95"
elif [[ "$MODEL_FAMILY" == "qwen3" ]]; then
    # 小模型快速通道：本地 Qwen3-8B（dense bf16 约 16GB）+ DFlash draft，2 张卡即可。
    TOKENIZER_MODE=""
    PARSER=""
    BLOCK_SIZE="128"
    DEFAULT_KV_FLAGS=""
    DEFAULT_ENGRAM_FLAGS=""
    DEFAULT_MAX_TOKENS="2048"
    DEFAULT_GPU_UTIL="0.85"
else
    TOKENIZER_MODE="deepseek_v4"
    PARSER="deepseek_v4"
    BLOCK_SIZE="32"
    DEFAULT_KV_FLAGS='--kv-cache-dtype fp8 --attention-config {"indexer_kv_dtype":"fp8"} --no-disable-hybrid-kv-cache-manager'
    DEFAULT_ENGRAM_FLAGS=""
    DEFAULT_MAX_TOKENS="2048"
    DEFAULT_GPU_UTIL="0.9"
fi
# KV_FLAGS 可覆盖：A3 不支持 FP8 attention，带 kv fp8 启动会触发平台层硬断言（VllmConfig 校验失败），
# 在 A3 上跑 v4 权重时传 KV_FLAGS= 置空。
KV_FLAGS="${KV_FLAGS-$DEFAULT_KV_FLAGS}"
ENGRAM_FLAGS="${ENGRAM_FLAGS-$DEFAULT_ENGRAM_FLAGS}"
MAX_TOKENS="${MAX_TOKENS:-$DEFAULT_MAX_TOKENS}"
GPU_UTIL="${GPU_UTIL:-$DEFAULT_GPU_UTIL}"
# 批量 H2D 恢复会占用大块主机锁页内存，主机内存紧张时用 BT_BULK_H2D=false 改为逐张量恢复。
BULK_H2D="${BT_BULK_H2D:-true}"
# DP size 可覆盖：默认 4（测试人员原始 decode 拓扑）。A3（64GB 卡）上权重至少需要 8 路切分，用 DP_SIZE=8。
DP_SIZE="${DP_SIZE:-4}"
if [[ "$MODEL_FAMILY" == "qwen3" ]]; then
    # dense 模型不支持 external data parallel（Non-MoE 报错），qwen3 固定单进程直接启动；
    # 单进程内已同时包含 target 与 draft 两套快照，验证点不受影响。
    DP_SIZE=1
fi
# 端口可覆盖：与其他场景（如 01）并行运行时必须错开，否则 API / DP rpc /
# torch.distributed / KV 传输端口互相冲突，端口探测也会串场。
# 独占机器时保持测试人员原始值：API 10000 起、rpc 12325、kv 30100。
BASE_PORT="${BT_BASE_PORT:-10000}"
RPC_PORT="${BT_RPC_PORT:-12325}"
KV_PORT="${BT_KV_PORT:-30100}"
# A5 原始配置为 4（MXFP）；A3 当前算子仅支持 0/2，验证时显式传 0。
COMBINE_QUANT_MODE="${COMBINE_QUANT_MODE:-4}"
LOG="${LOG_DIR}/02_mtp.log"
HOST_IP="${HOST_IP}"   # 由 common.sh 自动探测本机 IP

echo "=============================================="
log_info "问题 4 验证：MTP target/drafter 共用 checkpoint_path"
log_info "共享目录: $SHARED_CKPT"
echo "=============================================="
dump_snapshot_tree "$SHARED_CKPT" "启动前目录结构"
BEFORE_COUNT=$(count_fingerprint_dirs "$SHARED_CKPT")
log_info "启动前 fingerprint 子目录数: $BEFORE_COUNT"

# ---- 严格复制测试人员 decode 端原始命令（w4a4c8 + dsv4 + DP=4），仅改 checkpoint_path ----
# NodeManager 实际行为：DP=4 用 4 个独立 vllm serve（rank 0..3，端口 BASE_PORT 起步长 2）
# 默认走 bigtensorloader；LOAD_FORMAT=auto 可做 A/B 对照，用默认加载器跑同一模型，
# 用来区分「快照恢复引入的问题」和「模型/量化配置本身的问题」。
# （必须在 CMD 数组展开前赋默认值：set -u 下引用未定义变量会直接中止脚本。）
LOAD_FORMAT="${LOAD_FORMAT:-bigtensorloader}"
CMD=(
    vllm serve
    --data-parallel-size "$DP_SIZE"
    --tensor-parallel-size 1
    --pipeline-parallel-size 1
    --prefill-context-parallel-size 1
    --data-parallel-rpc-port "$RPC_PORT"
    --served-model-name dsv4
    --model "$MODEL"
    --seed 1024
    --max-num-batched-tokens "$MAX_TOKENS"
    --max-num-seqs 56
    --block-size "$BLOCK_SIZE"
    $KV_FLAGS
    $ENGRAM_FLAGS
    --no-enable-prefix-caching
    --load-format "$LOAD_FORMAT"
    --trust-remote-code
    --gpu-memory-utilization "$GPU_UTIL"
    --disable-access-log-for-endpoints /health,/metrics,/snapshot/health,/v1/fault_tolerance/status
)
# 族相关参数：qwen3 小模型走最小配置（无 EP / 无 DeepSeek tokenizer / 无 KV 传输 / eager）；
# v4/v41 严格沿用测试人员原始参数。
if [[ "$MODEL_FAMILY" == "qwen3" ]]; then
    SPEC_MODEL="${SPEC_MODEL:-/home/cyz/weights/Qwen3-8B-DFlash-b16}"
    # W8A8/msmodelslim 量化权重需 QUANT=ascend；bf16 权重保持 none。
    QUANT="${QUANT:-none}"
    CMD+=(
        --max-model-len 4096
        --enforce-eager
        --speculative-config "{\"method\":\"dflash\",\"model\":\"${SPEC_MODEL}\",\"num_speculative_tokens\":3}"
    )
    if [[ "$QUANT" != "none" ]]; then
        CMD+=(--quantization "$QUANT")
    fi
else
    CMD+=(
        --enable-expert-parallel
        --max-model-len 1048576
        --async-scheduling
        --tokenizer-mode "$TOKENIZER_MODE"
        --tool-call-parser "$PARSER"
        --enable-auto-tool-choice
        --reasoning-parser "$PARSER"
        --speculative-config '{"num_speculative_tokens":5,"method":"dspark","enforce_eager":false}'
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
        --kv-transfer-config "{\"kv_connector\":\"MooncakeHybridConnector\",\"kv_role\":\"kv_consumer\",\"kv_port\":\"${KV_PORT}\",\"kv_load_failure_policy\":\"fail\",\"engine_id\":\"1\",\"kv_connector_extra_config\":{\"prefill\":{\"dp_size\":1,\"tp_size\":1,\"pp_size\":1},\"decode\":{\"dp_size\":${DP_SIZE},\"tp_size\":1,\"pp_size\":1}}}"
        --additional-config "{\"ascend_compilation_config\":{\"enable_npugraph_ex\":true,\"enable_static_kernel\":false},\"enable_cpu_binding\":true,\"multistream_overlap_shared_expert\":true,\"recompute_scheduler_enable\":true,\"enable_shared_expert_dp\":true,\"combine_quant_mode\":${COMBINE_QUANT_MODE}}"
        --cp-kv-cache-interleave-size 1
    )
fi

if [[ "$LOAD_FORMAT" == "bigtensorloader" ]]; then
    CMD+=(--model-loader-extra-config "{\"fast_restore\":true,\"checkpoint_path\":\"${SHARED_CKPT}\",\"verify\":\"none\",\"bulk_h2d\":${BULK_H2D}}")
fi
log_info "load_format=$LOAD_FORMAT"

# ---- 启动引擎（qwen3 单进程直接启动；DeepSeek 族沿用 external DP 多进程）----
if [[ "$MODEL_FAMILY" == "qwen3" ]]; then
    Q3_DEV="${BT_DEVICES:-0}"
    Q3_DEV="${Q3_DEV%% *}"
    launch_engine_direct CMD "${LOG_DIR}/02_mtp_rank0.log" "$Q3_DEV" "$BASE_PORT"
else
    start_dp_engines CMD "${LOG_DIR}/02_mtp" "$DP_SIZE" "$HOST_IP" "$BASE_PORT"
fi

# ---- 等待所有 rank 监听 ----
if ! wait_for_dp_ports "$DP_SIZE" "$BASE_PORT"; then
    for ENGINE_LOG in "${ENGINE_LOGS[@]}"; do
        show_log_excerpt "$ENGINE_LOG" "ERROR|Error|Traceback|FAILED" 3
    done
    kill_all_engines
    fail "MTP 引擎启动失败"
fi
pass "MTP 引擎的所有 DP rank 均已监听"
record_load_timing "02 mtp (fresh轮)" "${ENGINE_LOGS[0]}"

log_info "等待 90s 让 target 和 drafter 快照都落地..."
sleep 90

# ---- 验证点 1：每个 rank 都应产生两个不同的 hash 子目录（target 一个，drafter 一个）----
dump_snapshot_tree "$SHARED_CKPT" "启动后目录结构"
AFTER_COUNT=$(count_fingerprint_dirs "$SHARED_CKPT")
NEW_DIRS=$(( AFTER_COUNT - BEFORE_COUNT ))
log_info "新增 fingerprint 子目录数: $NEW_DIRS"

# 4 个 rank，每个 rank 有 target+drafter = 8 个 hash 目录（rank 间因 kv_role/model_role 一致会共享）
# 保守判定：至少应有 2 个新目录（target 和 drafter 各 1 个）
if (( NEW_DIRS < 2 )); then
    for ENGINE_LOG in "${ENGINE_LOGS[@]}"; do
        show_log_excerpt "$ENGINE_LOG" "snapshot|BigTensor|drafter|target" 2
    done
    kill_all_engines
    fail "target 和 drafter 应各产生独立 hash 目录（期望 ≥2，实际 $NEW_DIRS）"
fi
pass "target 和 drafter 各产生了独立的 hash 目录（新增 $NEW_DIRS）"

# ---- 验证点 2：每个 hash 目录下应有 .json + .snapshot 文件 ----
MISSING_FILES=0
while IFS= read -r -d '' subdir; do
    for ext in json snapshot; do
        if ! find "$subdir" -name "*.$ext" -print -quit | grep -q .; then
            log_error "  $subdir 下缺少 .$ext 文件"
            MISSING_FILES=$(( MISSING_FILES + 1 ))
        fi
    done
done < <(find "$SHARED_CKPT" -maxdepth 1 -mindepth 1 -type d -print0)

if (( MISSING_FILES > 0 )); then
    kill_all_engines
    fail "$MISSING_FILES 个 hash 目录缺少 .json 或 .snapshot 文件"
fi
pass "每个 hash 目录下都有 .json 和 .snapshot 文件"

# ---- 验证点 3：日志无 FAILED 标记 ----
if grep -qE "snapshot save FAILED|snapshot background disk write FAILED|snapshot restore FAILED" "${ENGINE_LOGS[@]}"; then
    for ENGINE_LOG in "${ENGINE_LOGS[@]}"; do
        show_log_excerpt "$ENGINE_LOG" "FAILED" 3
    done
    kill_all_engines
    fail "日志含 FAILED 标记"
fi
pass "无 FAILED 标记"

# ---- 验证点 4（关键）：重启一次，应命中各自的 fast restore，不冲突 ----
log_info "关闭引擎，做第二次启动以验证 fast restore 命中"
kill_all_engines
sleep 10

if [[ "$MODEL_FAMILY" == "qwen3" ]]; then
    launch_engine_direct CMD "${LOG_DIR}/02_mtp_rank0.log_2nd" "$Q3_DEV" "$BASE_PORT"
else
    start_dp_engines CMD "${LOG_DIR}/02_mtp" "$DP_SIZE" "$HOST_IP" "$BASE_PORT" "_2nd"
fi

if ! wait_for_dp_ports "$DP_SIZE" "$BASE_PORT"; then
    for ENGINE_LOG in "${ENGINE_LOGS[@]}"; do
        show_log_excerpt "$ENGINE_LOG" "ERROR|Error|Traceback|FAILED" 3
    done
    kill_all_engines
    fail "第二次启动失败"
fi

# 统计第二次启动（rank0 日志）中 'snapshot restore' 出现次数
RESTORE_LOG="${LOG_DIR}/02_mtp_rank0.log_2nd"
if [[ ! -f "$RESTORE_LOG" ]]; then
    # 回退：看所有日志
    RESTORE_COUNT=$(grep -cE "snapshot restore" "${ENGINE_LOGS[@]}" || true)
else
    RESTORE_COUNT=$(grep -cE "snapshot restore" "$RESTORE_LOG" || true)
fi
log_info "第二次启动 'snapshot restore' 出现次数: $RESTORE_COUNT"
if (( RESTORE_COUNT < 2 )); then
    for ENGINE_LOG in "${ENGINE_LOGS[@]}"; do
        show_log_excerpt "$ENGINE_LOG" "snapshot|drafter|target" 2
    done
    kill_all_engines
    fail "第二次启动应至少 2 次 snapshot restore（target 和 drafter 各一次），实际 $RESTORE_COUNT"
fi
pass "第二次启动 target 和 drafter 各自命中 fast restore（$RESTORE_COUNT 次）"
record_load_timing "02 mtp (restore轮)" "$RESTORE_LOG"
compare_load_timing "02 mtp rank0 load_model" "${LOG_DIR}/02_mtp_rank0.log" "$RESTORE_LOG"

kill_all_engines

echo ""
echo "=============================================="
pass "MTP target/drafter 隔离验证通过"
echo "=============================================="
