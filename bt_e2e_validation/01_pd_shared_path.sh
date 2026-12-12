#!/bin/bash
# 问题 1：多 P、多 D 共用 checkpoint_path 时 rank 文件冲突
# 验证：让 P 和 D 使用**同一个** checkpoint_path（不再像测试人员那样手工分 prefill/decode），
#       指纹应自动按 kv_role 区分目录，避免写入冲突。
#
# 用法：
#   单机（8 卡，推荐）：bash 01_pd_shared_path.sh both
#     prefill 用 NPU 0-3（PCP4），decode 用 NPU 4-7（DP4），API 端口错开。
#     A3（64GB 卡）跑 V4-Flash 需 16 张卡：DECODE_DP=8 PREFILL_PCP=8，
#     prefill 用 8 张卡，decode 用另外 8 张卡。
#   跨机（原设计）：
#     work-19: bash 01_pd_shared_path.sh prefill
#     work-11: bash 01_pd_shared_path.sh decode
#   小模型快速通道（A3 共享机器推荐）：MODEL_FAMILY=qwen3 + 本地 Qwen3-8B-W8A8，
#     prefill 1 张卡 + decode 1 张卡即可完整验证 kv_role 指纹隔离：
#     MODEL=/home/cyz/weights/Qwen3-8B-W8A8 MODEL_FAMILY=qwen3 QUANT=ascend PREFILL_PCP=1 \
#       BT_PREFILL_DEVICES=0 BT_DEVICES="1" bash 01_pd_shared_path.sh both
#
# 退出码：0=PASS，非 0=FAIL

set -u
ROLE="${1:-}"
if [[ "$ROLE" != "prefill" && "$ROLE" != "decode" && "$ROLE" != "both" ]]; then
    echo "用法: $0 {both|prefill|decode}" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

# 安装退出/中断兜底清理，并清理上次运行残留的引擎
install_cleanup_trap
show_vllm_processes
kill_stale_vllm
# 插件未生效时直接失败，避免启动引擎后才报 CUDA / 架构错误
check_model_plugin || fail "vllm_ascend 模型注册插件未生效（原因见上方 PLUGIN MISSING 输出）"

# ---- 关键改动：P 和 D 用**同一个**父目录 ----
SHARED_CKPT="${SNAPSHOT_ROOT}/pd_shared"
mkdir -p "$SHARED_CKPT"

# 默认 bigtensorloader；LOAD_FORMAT=auto 用默认加载器做 A/B 基线
# （set -u 下必须在数组展开前赋默认值）
LOAD_FORMAT="${LOAD_FORMAT:-bigtensorloader}"
BULK_H2D="${BT_BULK_H2D:-true}"
LOADER_EXTRA_FLAG="--model-loader-extra-config {\"fast_restore\":true,\"checkpoint_path\":\"${SHARED_CKPT}\",\"verify\":\"none\",\"bulk_h2d\":${BULK_H2D}}"
if [[ "$LOAD_FORMAT" != "bigtensorloader" ]]; then
    LOADER_EXTRA_FLAG=""
fi
log_info "load_format=$LOAD_FORMAT bulk_h2d=$BULK_H2D"

MODEL="${MODEL:-/mnt/share/weight/DeepSeek-V4-Flash-0731-w4a4c8-new}"
# 模型族相关参数：默认沿用测试人员 DSV4-Flash 原始值；A3 上换 V4.1 权重时设 MODEL_FAMILY=v41
# （V4.1 参照 04 脚本已验证的参数：tokenizer/parser=deepseek_v41、block-size=128、不启用 kv fp8）
MODEL_FAMILY="${MODEL_FAMILY:-v4}"
# A5 原始配置为 4（MXFP）；A3 当前算子仅支持 0/2，验证时显式传 0。
COMBINE_QUANT_MODE="${COMBINE_QUANT_MODE:-4}"
# decode 的 DP 数、prefill 的 PCP 数可覆盖：A5（96GB 卡）沿用测试人员原始值 4/4；
# A3（64GB 卡）上 V4-Flash 权重需至少 8 路切分，否则每卡权重约 57GB 放不下 KV cache，
# 需 DECODE_DP=8 PREFILL_PCP=8（prefill 8 张卡 + decode 8 张卡，共 16 张）。
DECODE_DP="${DECODE_DP:-4}"
PREFILL_PCP="${PREFILL_PCP:-4}"
if [[ "$MODEL_FAMILY" == "qwen3" ]]; then
    # 进程内 DP 下父进程（dp=组大小）与每个 EngineCore（dp=1）对 extra config 的
    # dp_size 校验期望不同，check_kv_extra_config 无法同时满足，decode 固定单卡
    # 单进程；多 rank 写同一指纹目录的场景已由 DeepSeek 场景（external DP8）覆盖。
    DECODE_DP=1
fi
if [[ "$MODEL_FAMILY" == "v41" ]]; then
    TOKENIZER_MODE="deepseek_v41"
    PARSER="deepseek_v41"
    BLOCK_SIZE="128"
    DEFAULT_KV_FLAGS=""
    # V4.1 官方部署配置：engram 表放主机内存；留在设备侧时 A3 每卡约占 11.5GB，显存放不下 KV cache。
    DEFAULT_ENGRAM_FLAGS='--engram-config {"cpu_offload":true,"dp_shared_memory":true}'
elif [[ "$MODEL_FAMILY" == "qwen3" ]]; then
    # 小模型快速通道：本地 Qwen3-8B（dense bf16 约 16GB）。P/D 同模型同路径、不同 kv_role，
    # 与原始场景完全等价地覆盖问题 1 的指纹隔离逻辑。
    TOKENIZER_MODE=""
    PARSER=""
    BLOCK_SIZE="128"
    DEFAULT_KV_FLAGS=""
    DEFAULT_ENGRAM_FLAGS=""
else
    TOKENIZER_MODE="deepseek_v4"
    PARSER="deepseek_v4"
    BLOCK_SIZE="32"
    DEFAULT_KV_FLAGS='--kv-cache-dtype fp8 --attention-config {"indexer_kv_dtype":"fp8"} --no-disable-hybrid-kv-cache-manager'
    DEFAULT_ENGRAM_FLAGS=""
fi
# KV_FLAGS 可覆盖：A3 不支持 FP8 attention，带 kv fp8 启动会触发平台层硬断言（VllmConfig 校验失败），
# 在 A3 上跑 v4 权重时传 KV_FLAGS= 置空。
KV_FLAGS="${KV_FLAGS-$DEFAULT_KV_FLAGS}"
ENGRAM_FLAGS="${ENGRAM_FLAGS-$DEFAULT_ENGRAM_FLAGS}"
LOG="${LOG_DIR}/01_pd_${ROLE}.log"

# ---- 启动前 dump ----
echo "=============================================="
log_info "问题 1 验证：PD 共用 checkpoint_path"
log_info "角色: $ROLE"
log_info "共享目录: $SHARED_CKPT"
echo "=============================================="
dump_snapshot_tree "$SHARED_CKPT" "启动前目录结构"
BEFORE_COUNT=$(count_fingerprint_dirs "$SHARED_CKPT")
log_info "启动前 fingerprint 子目录数: $BEFORE_COUNT"

# ---- 构造启动命令（严格复制测试人员参数，仅改 checkpoint_path）----
build_cmd() {  # $1 = prefill | decode
    local ROLE="$1"
    if [[ "$ROLE" == "prefill" ]]; then
        KV_ROLE="kv_producer"
        KV_PORT="30000"
        ENGINE_ID="3"
        HOST="$HOST_IP"
        DP=1
        PCP="$PREFILL_PCP"
        MAX_SEQS=16
        MAX_TOKENS=8192
        ADDITIONAL_CFG='{"enable_cpu_binding":true,"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"enable_shared_expert_dp":true}'
        ENFORCE_EAGER_FLAG="--enforce-eager"
        SPEC_ENFORCE_EAGER="true"
        COMPILATION_FLAG=""
        ASYNC_FLAG=""
    else
        KV_ROLE="kv_consumer"
        KV_PORT="30100"
        ENGINE_ID="1"
        HOST="${HOST_IP}"
        DP="$DECODE_DP"
        PCP=1
        MAX_SEQS=56
        MAX_TOKENS=1024
        ADDITIONAL_CFG="{\"ascend_compilation_config\":{\"enable_npugraph_ex\":true,\"enable_static_kernel\":false},\"enable_cpu_binding\":true,\"multistream_overlap_shared_expert\":true,\"recompute_scheduler_enable\":true,\"enable_shared_expert_dp\":true,\"combine_quant_mode\":${COMBINE_QUANT_MODE}}"
        ENFORCE_EAGER_FLAG=""
        SPEC_ENFORCE_EAGER="false"
        COMPILATION_FLAG='--compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY"}'
        ASYNC_FLAG="--async-scheduling"
    fi

    # 小模型快速通道调整：dense bf16，无 EP/投机/DeepSeek tokenizer；连接器改用
    # CI 在 A3 验证过的 MooncakeConnectorV1（P/D 监听端口错开，与上游 PD E2E 一致）。
    if [[ "$MODEL_FAMILY" == "qwen3" ]]; then
        ASYNC_FLAG=""
        ADDITIONAL_CFG=""
        if [[ "$ROLE" == "prefill" ]]; then
            KV_PORT="30000"
        else
            KV_PORT="30200"
        fi
    fi
    local ADDITIONAL_FLAG=""
    if [[ -n "$ADDITIONAL_CFG" ]]; then
        ADDITIONAL_FLAG="--additional-config $ADDITIONAL_CFG"
    fi

    # shellcheck disable=SC2089
    CMD=(
        vllm serve
        --data-parallel-size "$DP"
        --tensor-parallel-size 1
        --pipeline-parallel-size 1
        --prefill-context-parallel-size "$PCP"
        --data-parallel-rpc-port "$([ "$ROLE" = prefill ] && echo 12321 || echo 12325)"
        --served-model-name dsv4
        --model "$MODEL"
        --seed 1024
        --max-num-batched-tokens "$MAX_TOKENS"
        --max-num-seqs "$MAX_SEQS"
        $ASYNC_FLAG
        --block-size "$BLOCK_SIZE"
        $KV_FLAGS
        $ENGRAM_FLAGS
        --load-format "$LOAD_FORMAT"
        $LOADER_EXTRA_FLAG
        --trust-remote-code
        --gpu-memory-utilization 0.9
        --disable-access-log-for-endpoints /health,/metrics,/snapshot/health,/v1/fault_tolerance/status
    )
    if [[ "$MODEL_FAMILY" == "qwen3" ]]; then
        # W8A8/msmodelslim 量化权重需 QUANT=ascend；bf16 权重保持 none。
        QUANT="${QUANT:-none}"
        # extra config 的 dp_size 描述的是当前引擎自身的并行度：进程内 DP 下每个
        # EngineCore 的 data_parallel_size=1（check_kv_extra_config 按此校验），
        # 对端引擎数量由 Mooncake 握手自动发现，与上游 PD E2E 的声明方式一致。
        CMD+=(
            --max-model-len 4096
            $COMPILATION_FLAG
            --kv-transfer-config "{\"kv_connector\":\"MooncakeConnectorV1\",\"kv_role\":\"${KV_ROLE}\",\"kv_port\":\"${KV_PORT}\",\"kv_connector_extra_config\":{\"prefill\":{\"dp_size\":1,\"tp_size\":1},\"decode\":{\"dp_size\":1,\"tp_size\":1}}}"
        )
        if [[ "$QUANT" != "none" ]]; then
            CMD+=(--quantization "$QUANT")
        fi
    else
        CMD+=(
            --enable-expert-parallel
            --max-model-len 1048576
            --tokenizer-mode "$TOKENIZER_MODE"
            --tool-call-parser "$PARSER"
            --enable-auto-tool-choice
            --reasoning-parser "$PARSER"
            --speculative-config "{\"num_speculative_tokens\":5,\"method\":\"dspark\",\"enforce_eager\":${SPEC_ENFORCE_EAGER}}"
            $COMPILATION_FLAG
            --kv-transfer-config "{\"kv_connector\":\"MooncakeHybridConnector\",\"kv_role\":\"${KV_ROLE}\",\"kv_port\":\"${KV_PORT}\",\"kv_load_failure_policy\":\"fail\",\"engine_id\":\"${ENGINE_ID}\",\"kv_connector_extra_config\":{\"prefill\":{\"dp_size\":1,\"tp_size\":1,\"pp_size\":1},\"decode\":{\"dp_size\":${DECODE_DP},\"tp_size\":1,\"pp_size\":1}}}"
            $ADDITIONAL_FLAG
            --cp-kv-cache-interleave-size 1
        )
    fi
    # prefill 为 DP=1：不加 data-parallel-address/rank（否则 vLLM 判定 external LB 要求 DP>1）
    if [[ "$ROLE" == "prefill" ]]; then
        CMD+=(--host "$HOST" --port 10000 --no-enable-prefix-caching "$ENFORCE_EAGER_FLAG")
    fi
}

# ---- 启动 prefill（单进程；PCP4 需要暴露 4 张卡）----
launch_prefill() {
    local LOG="${LOG_DIR}/01_pd_prefill.log"
    build_cmd prefill
    log_info "启动 prefill 引擎（PCP4，device ${BT_PREFILL_DEVICES:-0,1,2,3}），日志：$LOG"
    printf '  %s\n' "${CMD[*]}"
    MASTER_ADDR="$HOST_IP" MASTER_PORT=9100 WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 \
    HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-1024}" \
    ASCEND_RT_VISIBLE_DEVICES="${BT_PREFILL_DEVICES:-0,1,2,3}" ASCEND_DEVICE_ID=0 \
        setsid "${CMD[@]}" >"$LOG" 2>&1 &
    local pid=$!
    record_engine_pid "$pid"
    ENGINE_LOGS+=("$LOG")
    log_info "prefill PID=$pid"
}

# ---- 启动 decode（4 个独立进程；both 模式默认用 NPU 4-7 避开 prefill 的 0-3）----
launch_decode() {  # $1 = from_both 时默认 BT_DEVICES="4 5 6 7"
    build_cmd decode
    if [[ "$MODEL_FAMILY" == "qwen3" ]]; then
        # dense 模型不支持 external data parallel：单进程 + 进程内 DP，
        # DECODE_DP 张卡经 ASCEND_RT_VISIBLE_DEVICES 暴露，共用一个 API 端口。
        local devs="${BT_DEVICES:-0,1}"
        devs="${devs// /,}"
        launch_engine_direct CMD "${LOG_DIR}/01_pd_decode_rank0.log" "$devs" 20000
    elif [[ "${1:-}" == "from_both" ]]; then
        BT_DEVICES="${BT_DEVICES:-4 5 6 7}" start_dp_engines CMD "${LOG_DIR}/01_pd_decode" "$DECODE_DP" "$HOST_IP" 20000
    else
        start_dp_engines CMD "${LOG_DIR}/01_pd_decode" "$DECODE_DP" "$HOST_IP" 20000
    fi
}

# ---- 等待所有 API 端口启动（默认 BT_START_TIMEOUT=1800s）----
wait_prefill_ready() { wait_for_port 10000; }
wait_decode_ready() {
    if [[ "$MODEL_FAMILY" == "qwen3" ]]; then
        wait_for_port 20000
    else
        wait_for_dp_ports "$DECODE_DP" 20000
    fi
}

ENGINE_LOGS=()
STARTUP_OK=0
if [[ "$ROLE" == "both" ]]; then
    # 单机：prefill（NPU 0-3）与 decode（NPU 4-7）共用同一个 checkpoint_path 同时存活
    launch_prefill
    if ! wait_prefill_ready; then
        show_log_excerpt "${ENGINE_LOGS[0]}" "ERROR|Error|Traceback|FAILED" 3
        kill_all_engines
        fail "prefill 引擎启动失败"
    fi
    pass "prefill 引擎 API 端口已监听"
    launch_decode from_both
    if ! wait_decode_ready; then
        for ENGINE_LOG in "${ENGINE_LOGS[@]:1}"; do
            show_log_excerpt "$ENGINE_LOG" "ERROR|Error|Traceback|FAILED" 3
        done
        kill_all_engines
        fail "decode 引擎启动失败"
    fi
    pass "decode 引擎的所有 API 端口均已监听"
    STARTUP_OK=1
elif [[ "$ROLE" == "prefill" ]]; then
    launch_prefill
    wait_prefill_ready && STARTUP_OK=1
    pass "prefill 引擎 API 端口已监听"
else
    launch_decode
    wait_decode_ready && STARTUP_OK=1
    pass "decode 引擎的所有 API 端口均已监听"
fi
if (( STARTUP_OK == 0 )); then
    for ENGINE_LOG in "${ENGINE_LOGS[@]}"; do
        show_log_excerpt "$ENGINE_LOG" "ERROR|Error|Traceback|FAILED" 3
    done
    kill_all_engines
    fail "引擎启动失败"
fi

# ---- 等待快照写入完成（both 模式两个角色都要落盘，NAS 上 60GB 写入需要更久）----
WAIT_SNAPSHOT=60
[[ "$ROLE" == "both" ]] && WAIT_SNAPSHOT=240
log_info "等待 ${WAIT_SNAPSHOT}s 让快照异步写入完成..."
sleep "$WAIT_SNAPSHOT"

# ---- 验证点 1：checkpoint_path 下应出现指纹子目录 ----
dump_snapshot_tree "$SHARED_CKPT" "启动后目录结构"
AFTER_COUNT=$(count_fingerprint_dirs "$SHARED_CKPT")
log_info "启动后 fingerprint 子目录数: $AFTER_COUNT"

# 单角色启动后应新增至少 1 个 hash 目录；both 模式 P+D 应新增至少 2 个
EXPECTED_NEW=1
[[ "$ROLE" == "both" ]] && EXPECTED_NEW=2
if (( AFTER_COUNT - BEFORE_COUNT < EXPECTED_NEW )); then
    for ENGINE_LOG in "${ENGINE_LOGS[@]}"; do
        show_log_excerpt "$ENGINE_LOG" "snapshot save|snapshot restore|BigTensor" 2
    done
    kill_all_engines
    fail "新增 fingerprint 子目录不足（期望 ≥$EXPECTED_NEW，实际 $BEFORE_COUNT → $AFTER_COUNT）"
fi
pass "新增了 $((AFTER_COUNT - BEFORE_COUNT)) 个 fingerprint 子目录（期望 ≥$EXPECTED_NEW）"

# ---- 验证点 2：日志中应出现 snapshot save 成功或 restore 成功 ----
if grep -qE "snapshot restore" "${ENGINE_LOGS[@]}"; then
    pass "日志含 snapshot restore（命中已有快照）"
elif grep -qE "snapshot save|save_snapshot disk write complete" "${ENGINE_LOGS[@]}"; then
    pass "日志含 snapshot save（首次写入）"
else
    log_warn "未找到 snapshot save/restore 关键字，请人工检查日志"
fi

# ---- 验证点 3：日志中不应有保存失败/服务退出 ----
if grep -qE "snapshot save FAILED|snapshot background disk write FAILED|snapshot restore FAILED" "${ENGINE_LOGS[@]}"; then
    for ENGINE_LOG in "${ENGINE_LOGS[@]}"; do
        show_log_excerpt "$ENGINE_LOG" "FAILED" 3
    done
    kill_all_engines
    fail "日志含 FAILED 标记"
fi
pass "无 FAILED 标记"

# ---- 记录权重加载耗时：本脚本单轮；同一 checkpoint_path 连跑两次（第二次命中快照），
# 两次记录会落在同一份 load_timing_summary.md 里形成 fresh/restore 对比 ----
if grep -qE "snapshot restore" "${ENGINE_LOGS[@]}"; then
    record_load_timing "01 pd-shared (restore轮)" "${ENGINE_LOGS[@]}"
else
    record_load_timing "01 pd-shared (fresh轮)" "${ENGINE_LOGS[@]}"
fi

# ---- 关闭引擎 ----
kill_all_engines

# ---- 最终判定 ----
echo ""
echo "=============================================="
log_info "角色 $ROLE 验证结束"
log_info "预期：P 和 D 都跑完后，$SHARED_CKPT 下应有 2 个不同的 hash 子目录"
log_info "当前 hash 子目录数: $(count_fingerprint_dirs "$SHARED_CKPT")"
echo "=============================================="
pass "$ROLE 端验证通过"
