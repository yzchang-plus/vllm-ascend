#!/bin/bash
# 只读诊断：找出占用 NPU 的进程，以及它们是由哪个进程启动的。
# 不结束任何进程，不修改任何文件；输出可整段贴回分析。
#
# 用法：bash bt_e2e_validation/97_npu_procs.sh
set -u

NPU_DEVICE_FD_PATTERN="/dev/(davinci|devmm_svm|hisysdev)"
RESTART_HINT_PATTERN="supervis|cron|systemd|watchdog|keepalive|monitor|tmux|screen|while true|nohup"
MAX_ANCESTOR_DEPTH=20

hdr() {
    echo
    echo "==================== $* ===================="
}

cmdline_of() {
    tr "\0" " " <"/proc/$1/cmdline" 2>/dev/null | cut -c1-240
}

cgroup_of() {
    tail -n1 "/proc/$1/cgroup" 2>/dev/null
}

hdr "基本信息"
echo "time  : $(date '+%F %T')"
echo "host  : $(hostname)"
echo "PID 1 : $(cmdline_of 1)"
MY_CGROUP="$(cgroup_of "$$")"
echo "本容器 cgroup: ${MY_CGROUP:0:200}"

hdr "npu-smi 进程表"
NPU_SMI_OUT="$(npu-smi info 2>/dev/null || true)"
if [[ -z "$NPU_SMI_OUT" ]]; then
    echo "(npu-smi 不可用)"
else
    echo "$NPU_SMI_OUT" | sed -n '/Process id/,$p' | cut -c1-160
fi

# npu-smi 进程表各版本列数不同：先在表头里定位 “Process id” 是第几列，再按列取 PID
NPU_PIDS="$(
    echo "$NPU_SMI_OUT" | awk '
        /Process id/ {
            n = split($0, h, "|")
            col = 0
            for (k = 2; k < n; k++) {
                gsub(/^ +| +$/, "", h[k])
                if (h[k] == "Process id") col = k
            }
            f = 1
            next
        }
        f && col {
            n = split($0, r, "|")
            if (n > col) {
                p = r[col]
                gsub(/ /, "", p)
                if (p ~ /^[0-9]+$/) print p
            }
        }' | sort -un
)"

# 兜底：本容器内打开了 NPU 设备文件的进程（npu-smi 未列出或已脱离父进程的残留 worker）
FD_PIDS=""
for fd_dir in /proc/[0-9]*/fd; do
    [[ -d "$fd_dir" ]] || continue
    pid="${fd_dir#/proc/}"
    pid="${pid%/fd}"
    if ls -l "$fd_dir" 2>/dev/null | grep -qE "$NPU_DEVICE_FD_PATTERN"; then
        FD_PIDS="$FD_PIDS $pid"
    fi
done

ALL_PIDS="$(
    printf '%s\n%s\n' "$NPU_PIDS" "$FD_PIDS" | tr ' ' '\n' | grep -E '^[0-9]+$' | sort -un
)"

hdr "占用 NPU 的进程及启动链"
if [[ -z "$ALL_PIDS" ]]; then
    echo "(未发现占用 NPU 的进程)"
fi
for pid in $ALL_PIDS; do
    if [[ ! -d "/proc/$pid" ]]; then
        echo "--- PID $pid: 不在本容器可见的进程空间内（属于宿主机或其他容器），无法查看启动方式"
        continue
    fi
    cg="$(cgroup_of "$pid")"
    if [[ "$cg" == "$MY_CGROUP" ]]; then
        owner="本容器"
    else
        owner="其他容器或宿主机"
    fi
    echo "--- PID $pid  [$owner]"
    ps -o pid=,ppid=,user=,lstart=,etime=,rss= -p "$pid" 2>/dev/null
    echo "    cmd    : $(cmdline_of "$pid")"
    echo "    cgroup : ${cg:0:200}"
    # 向上追到最顶层的祖先：它才是真正的启动者，worker 被杀后是否重建取决于它
    cur="$pid"
    top="$pid"
    depth=0
    while ((depth < MAX_ANCESTOR_DEPTH)); do
        ppid="$(awk '/^PPid:/{print $2}' "/proc/$cur/status" 2>/dev/null)"
        [[ -n "$ppid" && "$ppid" != "0" ]] || break
        ((ppid == 1)) && break
        cur="$ppid"
        top="$cur"
        ((depth++))
    done
    if [[ "$top" != "$pid" ]]; then
        echo "    最顶层祖先 PID $top:"
        ps -o pid=,ppid=,lstart=,etime= -p "$top" 2>/dev/null
        echo "      cmd: $(cmdline_of "$top")"
        echo "      cwd: $(readlink "/proc/$top/cwd" 2>/dev/null)"
    else
        echo "    由 PID 1 直接启动，或父进程已退出（容器入口或平台拉起，进程本身不会重建）"
    fi
done

hdr "本容器内可能的自动拉起机制"
ps -eo pid,ppid,etime,cmd 2>/dev/null | grep -Ei "$RESTART_HINT_PATTERN" | grep -v "grep -Ei" | cut -c1-200 | head -20 || true
echo "--- root 的 crontab:"
crontab -l 2>/dev/null | head -20 || echo "(无)"
echo "--- 定时/托管配置:"
ls -d /etc/cron.d /etc/cron.hourly /etc/cron.daily /etc/supervisor /etc/supervisord.conf /etc/init.d 2>/dev/null || echo "(无)"

hdr "判读方法"
cat <<'EOF'
- 进程标注“其他容器或宿主机”：由平台按重启策略自动拉起，杀掉会立即重建。
  需要联系其负责人或集群管理员停止对应任务，不要在容器内反复清理。
- 进程标注“本容器”，且最顶层祖先是 vllm serve：这是引擎父进程在重新拉起 worker。
  应先结束最顶层祖先，再结束剩余子进程；只杀 worker 无效。
- “自动拉起机制”里列出 supervisor、cron 或循环脚本：拉起机制就在其中。
EOF
echo "把以上全部输出贴回即可。"
