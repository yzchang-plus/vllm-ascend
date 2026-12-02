# BigTensorLoader 验证进度（交接文档）

- 分支：`origin/bigtensors`（fork: yzchang-plus/vllm-ascend），上游 PR #16734
- 目标：修复测试人员提出的 5 个问题，且不回归已验证合入的功能
- 最近验证时间：2026-12-01，机器 work-19（Ascend950DT ×8，torch 2.10.0+cpu / torch_npu 2.10.0.post7）

## 一、总体状态：5 个问题全部闭环

| # | 问题 | 状态 | 结论依据 |
|---|---|---|---|
| 1 | 多 P/D 共用 checkpoint_path 冲突 | **PASS** | 01 both E2E：prefill(PCP4)+decode(DP4) 共用目录，4 个 fingerprint 目录（16 份快照）零覆盖；二次启动全组 restore 命中 |
| 2 | 快照保存主机内存随模型线性增长 | **PASS** | 流式有界缓冲 UT；02 E2E 期间主机内存平稳 |
| 3 | `FRACTAL_NZ_C0_16`（format 50）不被识别 | **PASS** | 真实模型 47GB/rank 序列化成功（含 3D 转置 NZ、4D e8m0 MX scale）；restore 重建 NZ cast recipe；02/01 二次启动 restore 命中 |
| 4 | 投机推理 target/drafter 同 rank 写入冲突 | **PASS** | 02 E2E：target(48.8GB)/drafter(12.8GB) 独立目录、独立 sha256；二次启动各自 restore |
| 5 | 保存异常导致服务退出 | **PASS** | 03 E2E 两轮：save FAILED 后服务存活、chat completion 正常；fail-fast 生效 |

UT 现状：`pytest -sv tests/ut/model_loader/bigtensorloader` → **55 passed**（ND、format 29、packed NZ、NZ C0 变体、4D permuted MX scale、别名、容器、快照复用、损坏回退、有界缓冲、只读路径 fail-fast、组一致性 restore 决策、PCP bulk 防护）。

## 二、验证过程中发现并修复的问题（超出原 5 个）

1. **restore 组一致性**（产品缺陷）：原来每个 rank 独立决定 restore 或 fresh——任一 rank 快照缺失会导致组内
   "restore 权重 + fresh 权重"混用，集合通信（PCP weight-switch all-gather）参数不一致直接崩（HCCL EI0005）。
   修复：`_all_ranks_have_snapshot` MIN-reduce 同步，任一 rank 缺失则全组 fresh。
2. **PCP 拓扑禁用 bulk_h2d**（驱动限制）：bulk restore 把全部权重装进少数巨型共享 storage，
   weight-switch 的 HCCL all-gather 无法注册（AclrtMapMem 507899，A5 实测）。
   修复：检测 `prefill_context_parallel_size > 1` 自动降级 per-tensor 并打 warning。
3. **dsa_v1 sas metadata buffer 档位**（上游 bug）：`mixed_quant_sparse_flash_mla_metadata_fp8` 输出恒为 1024
   （A5 全维度实测），却被配在 2048 档，fp8 KV 启动必崩。修复：移回 1024 档。
4. **torch_npu e8m0 非连续 D2H 崩溃**（驱动 bug）：aicpu Transpose kernel 对 `float8_e8m0fnu` 视图直接崩
   （507018）。规避：permute 视图统一经连续 base 拷贝、恢复时重放。

## 三、性能数据（work-19 实测）

| 场景 | fresh load | fast restore | 说明 |
|---|---|---|---|
| 02 DP4（本地 NVMe 快照） | 345s 端口就绪 | **125s** | 快照建议放本地高速盘 |
| 02 DP4（NAS 快照） | 345s | 465s | NAS 读 ~157MB/s，收益被吃掉 |
| 01 prefill PCP4（NAS，per-tensor） | ~430s | ~180s（h2d） | per-tensor 模式 |

## 四、复验步骤（work-19，单机 8 卡）

```bash
cd /vllm-workspace/vllm-ascend
git fetch && git reset --hard origin/bigtensors

pytest -sv tests/ut/model_loader/bigtensorloader      # 期望 55 passed

# 问题 5（DP8；或 BT_DEVICES 指定空闲卡）
bash bt_e2e_validation/03_save_failure.sh

# 问题 2/3/4（DP4 + dspark；先清旧快照走完整判据）
rm -rf "${SNAPSHOT_ROOT:-/mnt/share/l00943473/bigtensor_validation}/mtp_shared"
bash bt_e2e_validation/02_mtp_target_drafter.sh

# 问题 1（prefill PCP4 + decode DP4 共用目录；both 单机一键模式）
rm -rf "${SNAPSHOT_ROOT:-/mnt/share/l00943473/bigtensor_validation}/pd_shared"
bash bt_e2e_validation/01_pd_shared_path.sh both
# 二次启动（不清目录）验证全组 restore：BT_BULK_H2D 无需指定，PCP 下自动 per-tensor
bash bt_e2e_validation/01_pd_shared_path.sh both
```

环境注意：
- 快照目录默认 `SNAPSHOT_ROOT=/mnt/share/l00943473/bigtensor_validation`（NAS）；性能验证建议本地 NVMe。
- 本机镜像设了 http_proxy：脚本已在引擎子进程自动清除。
- 启动超时默认 1800s，可 `BT_START_TIMEOUT=3600` 放宽；卡被占时 `BT_DEVICES="0 1 6 7"`。
- 出问题先跑 `bash bt_e2e_validation/99_diag.sh <日志前缀> <进程数>`（prefill 用 `99_diag.sh 01_pd_prefill 1`，
  注意 prefill 日志名无 `_rank0` 后缀，需要时直接 tail）。

## 五、已知无关问题（不阻塞本 PR）

1. **02 的 `--max-num-batched-tokens`**：测试人员原始命令的 1024 与 dspark 的 2048 buffer 需求冲突，
   脚本已改 2048。
2. **cudagraph capture 崩溃**：`No device metadata submission is in flight`（03 曾现），与加载无关；
   03 脚本默认 `cudagraph_mode=NONE` 绕开。
3. **强杀进程残留**：脚本已加按名补杀；手工清理 `pkill -9 -f "VLLMWorker"`。
4. **MoE dispatch 561002**：HCCL 通信窗口不足，脚本已注入 `HCCL_BUFFSIZE=1024`。
