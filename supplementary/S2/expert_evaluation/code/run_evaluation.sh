#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
expert_python="${EXPERT_PYTHON:-/home/nono/文档/ChatGPT/New project/embodied-nav-lab/.venv/bin/python}"
if [[ ! -x "$expert_python" ]]; then
  echo '原实验 Python 不可用；请用 EXPERT_PYTHON 指定已安装匹配依赖的 Python。' >&2
  exit 1
fi
exec "$expert_python" -B "$script_dir/evaluate_expert_baselines.py" "$@"
