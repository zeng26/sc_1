import subprocess
import os
import time

# ================= 配置中心 =================
# 你想测试的参数
N_LIST = [5000, 9999]  
STEPS = 500
THREADS = 20

# 定义要跑的版本 (名称 : 可执行文件路径)
TARGETS = [
    # {"name": "1. Baseline",   "cmd": "./build/v1_baseline"}, # 太慢了先注释掉
    # {"name": "2. Memory Opt", "cmd": "./build/v2_memory"},
   # {"name": "3. OpenMP Naive", "cmd": "./build/v3_omp_naive"},
    {"name": "3. OpenMP Final", "cmd": "./build/openmp_final"},
    {"name": "4. noraml thread", "cmd": "./build/v3_thread_baseline"},
    {"name": "5. User Pool   ", "cmd": "./build/thread_pool_baseline"},
]

# 设置环境变量 (NUMA 优化关键)
env_vars = os.environ.copy()
env_vars["OMP_PROC_BIND"] = "true"
env_vars["OMP_PLACES"] = "cores"
env_vars["OMP_WAIT_POLICY"] = "active" # 让 OpenMP 疯狗模式，公平竞争
# ===========================================

def run_benchmark():
    print(f"========== Starting Benchmark (Steps={STEPS}, Threads={THREADS}) ==========")
    
    for n in N_LIST:
        print(f"\n>>> Testing Grid Size: {n} x {n}")
        print("-" * 60)
        print(f"{'Version':<20} | {'Time (s)':<10} | {'Status'}")
        print("-" * 60)

        for target in TARGETS:
            # 构造命令: ./exe <N> <STEPS> <THREADS>
            cmd = [target["cmd"], str(n), str(STEPS), str(THREADS)]
            
            try:
                # 运行 C++ 程序，捕获输出
                # shell=False 更安全，env 传入环境变量
                start_t = time.time()
                # 这里的 capture_output=True 会隐藏 C++ 的 cout，只显示我们在 Python 里打印的
                # 如果你想看 C++ 详细输出，把 capture_output 改为 False
                proc = subprocess.run(cmd, capture_output=True, text=True, env=env_vars)
                end_t = time.time()
                
                # 从输出中提取时间 (假设你的 C++ 输出里包含 "Time: x.xx s")
                # 这里为了简单，直接计算 Python 侧统计的 Wall Time
                duration = end_t - start_t
                
                if proc.returncode == 0:
                    print(f"{target['name']:<20} | {duration:.4f} s   | ✅ Pass")
                else:
                    print(f"{target['name']:<20} | Failed       | ❌ Error")
                    print(proc.stderr) # 打印错误信息
            except FileNotFoundError:
                 print(f"{target['name']:<20} | Not Found    | ⚠️  Build first!")

if __name__ == "__main__":
    # 先检查有没有 build 目录
    if not os.path.exists("./build"):
        print("Error: 'build' directory not found. Please run 'cmake .. && make' first.")
    else:
        run_benchmark()