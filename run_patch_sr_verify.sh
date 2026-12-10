#!/usr/bin/env bash
# 一键复跑 patch_sr 的语义自检与全量分片对照验证。
# 优先使用 /workspace/.venv 中已装好的 CPU PyTorch；否则回退系统 python3。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG="$ROOT/patch_sr"
VENV_PY="$ROOT/.venv/bin/python"

if [[ -x "$VENV_PY" ]]; then
  PY="$VENV_PY"
else
  PY="$(command -v python3)"
  echo "[run] 未发现 $VENV_PY，使用 $PY（需已安装 torch/numpy；可运行 $PKG/setup_env.sh）"
fi

echo "[run] python: $($PY -c 'import sys; print(sys.executable, sys.version.split()[0])')"
"$PY" -c "import torch; print('[run] torch', torch.__version__, 'arch', __import__('platform').machine())"

echo "[run] === 1/2 PyTorch 语义自检 ==="
"$PY" "$PKG/semantics_check.py"

echo "[run] === 2/2 全量矩阵对照 ==="
"$PY" "$PKG/verify.py" "$@"

echo "[run] 完成。报告: $PKG/results/report.md"
