import subprocess
import time

# ================= 配置区域 =================
# 就像在 ros2 launch 里配置参数一样
config = {
    "executable": "./build/baseline", # 你的C++程序路径
    "N": [2000, 5000, 9999],             # 想测这三组网格
    "STEPS": 500,
    "THREADS": 20
}
# ===========================================

def run_simulation(n, steps, threads):
    print(f"\n[LAUNCHER] Starting simulation: N={n}, Steps={steps}, Threads={threads}")
    
    # 构造命令，相当于在终端敲: ./heat_solver 9999 500 20
    cmd = [
        config["executable"],
        str(n),
        str(steps),
        str(threads)
    ]
    
    # 运行 C++ 程序
    start_time = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    end_time = time.time()

    if result.returncode == 0:
        # 打印 C++ 的输出
        print(result.stdout)
        print(f"[LAUNCHER] Success! Total wall time: {end_time - start_time:.2f}s")
    else:
        print("[LAUNCHER] Error!")
        print(result.stderr)

if __name__ == "__main__":
    # 自动批量测试
    for n_val in config["N"]:
        run_simulation(n_val, config["STEPS"], config["THREADS"])