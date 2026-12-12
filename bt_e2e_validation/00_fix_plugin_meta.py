"""清理遮蔽新安装记录的旧 vllm_ascend 安装元数据。

旧环境常用 legacy develop 方式安装：仓库目录里残留的 vllm_ascend.egg-info 不含
ascend_model 入口点，又排在 sys.path 最前面，重新 pip install -e . 之后引擎仍然
读不到 ascend_model 插件，DeepSeek 模型会退回上游的 CUDA 实现。

本脚本只在已经存在含 ascend_model 的新安装记录时，才删除不含 ascend_model 的旧记录；
找不到新记录时不做任何删除。

用法：先执行 pip install -e . --no-deps，再在仓库目录执行
    python bt_e2e_validation/00_fix_plugin_meta.py
"""

import glob
import os
import shutil
import sys

METADATA_PATTERNS = ("vllm_ascend*.dist-info", "vllm_ascend*.egg-info")
REQUIRED_PLUGIN = "ascend_model"


def ascend_plugins(meta_dir):
    entry_points = os.path.join(meta_dir, "entry_points.txt")
    if not os.path.exists(entry_points):
        return []
    with open(entry_points, encoding="utf-8") as fh:
        return [line.split("=")[0].strip() for line in fh if line.startswith("ascend")]


def find_metadata_dirs():
    found = []
    for path in sys.path:
        path = path or os.getcwd()
        if not os.path.isdir(path):
            continue
        for pattern in METADATA_PATTERNS:
            for meta_dir in sorted(glob.glob(os.path.join(path, pattern))):
                if meta_dir not in found:
                    found.append(meta_dir)
    return found


def main():
    print("PYTHONPATH =", os.environ.get("PYTHONPATH"))
    found = find_metadata_dirs()
    for meta_dir in found:
        print("found:", meta_dir, "->", ascend_plugins(meta_dir))
    if not any(REQUIRED_PLUGIN in ascend_plugins(meta_dir) for meta_dir in found):
        print(f"未找到含 {REQUIRED_PLUGIN} 的安装记录，未删除任何内容；请先执行 pip install -e . --no-deps")
        return 1
    for meta_dir in found:
        if REQUIRED_PLUGIN not in ascend_plugins(meta_dir):
            shutil.rmtree(meta_dir)
            print("已删除旧记录:", meta_dir)
    print("处理完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
