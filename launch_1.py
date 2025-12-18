import subprocess
import os
import sys

# ================= 配置中心 =================
# 你想跑哪几组参数，在这里改就行了，完全不用重新编译 C++
tasks = [
    # 格式: (N, STEPS, THREADS)
    (2000, 500, 4),
    (5000, 500, 10),
    (9999, 500, 20)  # 你的极限测试
]
# ===========================================

def get_executable_path():
    # 自动找编译好的程序，通常在 build 目录下
    # 如果你在 build 目录运行脚本，就是当前目录
    if os.path.exists("./heat_solver"):
        return "./heat_solver"
    if os.path.exists("./build/heat_solver"):
        return "./build/heat_solver"
    # Windows 兼容
    if os.path.exists("./build/Debug/heat_solver.exe"):
        return "./build/Debug/heat_solver.exe"
    
    print("Error: 找不到编译好的 C++ 程序！请先运行 cmake && make")
    sys.exit(1)

def main():
    exe_path = get_executable_path()
    
    print(f"[Launcher] Found executable at: {exe_path}")

    for n, steps, threads in tasks:
        print(f"\n[Launcher] >>> Starting Task: N={n} <<<")
        
        # 构造命令: ./heat_solver 9999 500 20
        cmd = [exe_path, str(n), str(steps), str(threads)]
        
        try:
            # 运行并等待结束
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"[Launcher] Task failed with error: {e}")

if __name__ == "__main__":
    main()