#!/usr/bin/env bash
# 在本机（Linux, Python 3.11）创建 /workspace/.venv 并安装 CPU 版 PyTorch + numpy。
# 自动识别 aarch64 / x86_64，使用阿里云 PyTorch 轮子镜像；pip 依赖走阿里云 PyPI。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/.venv"
PYVER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
ARCH="$(uname -m)"
TORCH_VER="2.7.1"

echo "[setup] ROOT=$ROOT python=$PYVER arch=$ARCH"

if [[ ! -x "$VENV/bin/python" ]]; then
  python3 -m venv "$VENV" || {
    echo "[setup] python3 -m venv 失败（系统缺少 ensurepip/python3-venv）。"
    echo "[setup] 可用官方 get-pip 引导后: $VENV/bin/python /tmp/get-pip.py"
    exit 1
  }
fi

# 若 venv 内没有 pip（Debian 拆分 ensurepip 的情况），用 get-pip 引导。
if ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
  BOOT="$(mktemp -d)/get-pip.py"
  curl -fsSL -o "$BOOT" https://bootstrap.pypa.io/get-pip.py
  "$VENV/bin/python" -I "$BOOT"
fi

PIP="$VENV/bin/python -m pip"
"$PIP" install -q -i https://mirrors.aliyun.com/pypi/simple/ numpy==2.2.6

case "$ARCH" in
  aarch64|arm64)
    WHEEL="torch-${TORCH_VER}+cpu-cp311-cp311-manylinux_2_28_aarch64.whl"
    URL="https://mirrors.aliyun.com/pytorch-wheels/cpu/${WHEEL}"
    ;;
  x86_64|amd64)
    WHEEL="torch-${TORCH_VER}+cpu-cp311-cp311-manylinux_2_28_x86_64.whl"
    URL="https://mirrors.aliyun.com/pytorch-wheels/cpu/${WHEEL}"
    ;;
  *)
    echo "[setup] 未预置 $ARCH 的 CPU 轮子，改用 PyPI: $PIP install torch"
    "$PIP" install -q -i https://mirrors.aliyun.com/pypi/simple/ "torch==${TORCH_VER}"
    exit 0
    ;;
esac

DL="$(mktemp -d)/$WHEEL"
echo "[setup] 下载 $URL"
curl -fSL --retry 3 -o "$DL" "$URL"
"$PIP" install -q -i https://mirrors.aliyun.com/pypi/simple/ "$DL"

"$VENV/bin/python" -c "import torch, numpy; print('[setup] OK torch', torch.__version__, 'numpy', numpy.__version__)"
