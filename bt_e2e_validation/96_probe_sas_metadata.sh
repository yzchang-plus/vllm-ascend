#!/bin/bash
# 探针 v3：用真实模型参数测量 mixed_quant_sparse_flash_mla_metadata_fp8 的输出长度，
# 并扫描 batch/seq 组合，确认输出长度是否随输入变化（固定 buffer 上游 bug 的证据）。
# 用法：bash bt_e2e_validation/96_probe_sas_metadata.sh

set -u
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"

MODEL="${MODEL:-/mnt/share/weight/DeepSeek-V4-Flash-0731-w4a4c8-new}"

python3 - "$MODEL" <<'PY'
import json
import sys

import torch
import torch_npu  # noqa: F401
import vllm  # noqa: F401
from vllm_ascend.attention.mixed_quant_sparse_flash_mla import (
    mixed_quant_sparse_flash_mla_metadata_fp8,
)

model_dir = sys.argv[1]
cfg = json.load(open(f"{model_dir}/config.json"))
for k in ("num_attention_heads", "qk_nope_head_dim", "qk_rope_head_dim",
          "v_head_dim", "index_topk", "sliding_window"):
    print(f"config.{k} = {cfg.get(k)}")

heads = cfg.get("num_attention_heads", 16)
nope = cfg.get("qk_nope_head_dim", 128)
rope = cfg.get("qk_rope_head_dim", 64)
topk = cfg.get("index_topk", 2048)
sw = cfg.get("sliding_window", 4096)

dev = "npu:0"
# The operator itself reports "head_dim ... It should be 512" on this model,
# so probe with 512 plus the derived candidates as fallbacks.
head_dim_candidates = (512, nope + rope, nope)


def run(batch, q_per_seq, seq_len, head_dim, mask_mode):
    total_q = batch * q_per_seq
    qsl = torch.zeros(batch + 1, dtype=torch.int32, device=dev)
    for i in range(batch):
        qsl[i + 1] = qsl[i] + q_per_seq
    seqused_q = torch.full((batch,), q_per_seq, dtype=torch.int32, device=dev)
    seq_lens = torch.full((batch,), seq_len, dtype=torch.int32, device=dev)
    cu_ori = torch.zeros(batch + 1, dtype=torch.int32, device=dev)
    cu_cmp = torch.zeros(batch + 1, dtype=torch.int32, device=dev)
    for i in range(batch):
        cu_ori[i + 1] = cu_ori[i] + seq_len
        cu_cmp[i + 1] = cu_cmp[i] + (seq_len + 3) // 4
    try:
        out = mixed_quant_sparse_flash_mla_metadata_fp8(
            num_heads_q=heads,
            num_heads_kv=1,
            head_dim=head_dim,
            cu_seqlens_q=qsl,
            seqused_q=seqused_q,
            cu_seqlens_ori_kv=cu_ori,
            cu_seqlens_cmp_kv=cu_cmp,
            seqused_kv=seq_lens,
            max_seqlen_q=q_per_seq,
            max_seqlen_kv=seq_len,
            batch_size=batch,
            cmp_topk=topk,
            cmp_ratio=4,
            ori_mask_mode=mask_mode,
            cmp_mask_mode=3,
            ori_win_left=(sw - 1) if sw is not None else -1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_ND",
            has_ori_kv=True,
            has_cmp_kv=True,
        )
        return f"OK shape={tuple(out.shape)}"
    except Exception as e:
        return f"FAIL {str(e)[-120:]}"


print("\n=== head_dim 候选探测（batch=2, q=4, seq=64）===")
ok_head_dim = None
for hd in head_dim_candidates:
    r = run(2, 4, 64, hd, 4)
    print(f"head_dim={hd} mask=4: {r}")
    if r.startswith("OK") and ok_head_dim is None:
        ok_head_dim = hd
if ok_head_dim is None:
    print("所有 head_dim 候选都失败，请把完整报错贴回")
    sys.exit(1)

print(f"\n=== 用 head_dim={ok_head_dim} 扫描 batch/seq/mask（看输出长度是否可变）===")
for mask_mode in (0, 4):
    tag = "dspark" if mask_mode == 0 else "normal"
    for batch, q_per_seq, seq_len in ((1, 4, 64), (2, 4, 64), (56, 6, 1024), (336, 6, 1024)):
        r = run(batch, q_per_seq, seq_len, ok_head_dim, mask_mode)
        print(f"mask={mask_mode}({tag}) batch={batch:3d} q={q_per_seq} seq={seq_len:4d}: {r}")
PY
