import torch

def main():
    print("=" * 50)
    print("PyTorch CUDA 测试")
    print("=" * 50)

    # 1. 基础信息
    print(f"PyTorch 版本      : {torch.__version__}")
    print(f"CUDA 是否可用     : {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("\n❌ CUDA 不可用，请检查：")
        print("   1. Windows 端 NVIDIA 驱动是否正常（在 WSL 中运行 nvidia-smi）")
        print("   2. 安装的 PyTorch 是否为 CUDA 版本（cu124/cu126 等）")
        return

    # 2. 设备信息
    print(f"CUDA 版本         : {torch.version.cuda}")
    print(f"cuDNN 版本        : {torch.backends.cudnn.version()}")
    print(f"GPU 数量          : {torch.cuda.device_count()}")
    print(f"当前 GPU          : {torch.cuda.get_device_name(0)}")
    print(f"计算能力          : {torch.cuda.get_device_capability(0)}")

    # 3. 实际计算测试
    device = torch.device("cuda:0")
    a = torch.randn(1000, 1000, device=device)
    b = torch.randn(1000, 1000, device=device)

    # 预热
    for _ in range(3):
        c = torch.matmul(a, b)
    torch.cuda.synchronize()

    # 计时
    import time
    start = time.time()
    for _ in range(20):
        c = torch.matmul(a, b)
    torch.cuda.synchronize()
    elapsed = (time.time() - start) / 20

    print(f"\n矩阵乘法 1000x1000 平均耗时: {elapsed*1000:.3f} ms")
    print(f"结果张量设备      : {c.device}")
    print(f"结果张量形状      : {tuple(c.shape)}")

    # 4. 显存信息
    print(f"\n显存已分配        : {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
    print(f"显存缓存          : {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")

    print("\n✅ CUDA 测试通过！")

if __name__ == "__main__":
    main()

