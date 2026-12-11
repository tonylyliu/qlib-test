#!/usr/bin/env bash
set -u

echo "=========================================="
echo "1. 检查 uv 与 Python 环境"
echo "=========================================="
if command -v uv >/dev/null 2>&1; then
  echo "[OK] uv: $(uv --version)"
else
  echo "[WARN] 未检测到 uv（可通过 curl -LsSf https://astral.sh/uv/install.sh | sh 安装）"
fi

if command -v python3 >/dev/null 2>&1; then
  echo "[OK] 系统 python3: $(python3 --version)"
else
  echo "[WARN] 未检测到系统 python3"
fi

if [ -d ".venv" ] && [ -x ".venv/bin/python" ]; then
  echo "[OK] 当前目录 .venv Python: $(.venv/bin/python --version)"
  PY_BIN=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY_BIN="python3"
else
  PY_BIN=""
fi

echo ""
echo "=========================================="
echo "2. 检查 NVIDIA 驱动与 CUDA 工具"
echo "=========================================="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  nvidia-smi | grep -E "CUDA Version" || true
else
  echo "[FAIL] 未检测到 nvidia-smi。请确认 Windows 11 已安装 NVIDIA 驱动并启用 WSL2 GPU 支持。"
fi

if command -v nvcc >/dev/null 2>&1; then
  echo "[OK] nvcc: $(nvcc --version | tail -n 1)"
else
  echo "[INFO] 未检测到系统 nvcc（使用 PyTorch 自带 CUDA runtime 时通常不影响训练，编译自定义算子时可能需要）"
fi

echo ""
echo "=========================================="
echo "3. 检查 PyTorch 与 CUDA 张量计算"
echo "=========================================="
if [ -n "$PY_BIN" ]; then
  "$PY_BIN" - <<'EOF'
import sys

print("所用 Python 路径:", sys.executable)
try:
    import torch
    print("PyTorch 版本:", torch.__version__)
    print("CUDA 是否可用 (cuda.is_available):", torch.cuda.is_available())
    print("编译所用 CUDA 版本 (version.cuda):", torch.version.cuda)
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        print("GPU 数量:", device_count)
        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            vram_gb = props.total_memory / (1024 ** 3)
            print(f"  - GPU[{i}]: {props.name} | 显存: {vram_gb:.2f} GB |算力: {props.major}.{props.minor}")
        # 执行一次小型矩阵乘法验证真实 GPU 计算与显存分配
        a = torch.randn((1024, 1024), device="cuda")
        b = torch.randn((1024, 1024), device="cuda")
        c = a @ b
        torch.cuda.synchronize()
        print("[OK] GPU 矩阵乘法测试通过，结果均值:", float(c.mean().item()))
    else:
        print("[WARN] torch.cuda.is_available() 为 False，当前可能为 CPU 版 PyTorch 或驱动/CUDA 未就绪。")
except ImportError:
    print("[INFO] 当前 Python 环境尚未安装 torch。")
except Exception as e:
    print("[FAIL] PyTorch GPU 检测异常:", repr(e))
EOF
else
  echo "[WARN] 跳过 PyTorch 检测：未找到可用 Python 解释器。"
fi

echo ""
echo "=========================================="
echo "检测完成"
echo "=========================================="

