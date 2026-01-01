#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#include <stdio.h>
#define Type_x  35
#define Type_y  6
#define Type_z  6
#define Pading 1
#define NN 200
#define Steps 500
#define SX 35
#define SY 6
#define SZ 6
// --- 物理常数 ---
const double C0 = 299792458.0;
const double MU0 = 4.0 * M_PI * 1e-7;
const double EPS0 = 8.8541878e-12;
const double PI = 3.14159265358979323846;

#define CHECK(call)\
do\
{\
    const cudaError_t error=call;\
    if(error!=cudaSuccess)\
    {\
        printf("Error:%s:%d, ",__FILE__,__LINE__);\
        printf("code:%d, reason:%s\n",error,cudaGetErrorString(error));\
        exit(1);\
    }\
}while(0)


struct grid_soa {
    float *Ex, *Ey, *Ez;
    float *Hx, *Hy, *Hz;
};


// 宏定义 Shared Memory 的尺寸
// Block (32, 4, 4) -> 需要加载 (34, 6, 6)。
// 为了 Bank Conflict 优化，X 设为 35 (奇数)


__global__ void update_E_shared(
     float* __restrict__ Ex, 
    float* __restrict__ Ey, 
    float* __restrict__ Ez,
    const float* __restrict__ Hx, 
    const float* __restrict__ Hy, 
    const float* __restrict__ Hz,
    int N, float Ce) 
{
    // 1. 定义 Shared Memory
    // 我们需要 Hx, Hy, Hz 来算 E。
    // 警告：3 * 35 * 6 * 6 * 4 bytes ≈ 15 KB，没问题。
    __shared__ float s_Hx[SZ][SY][SX];
    __shared__ float s_Hy[SZ][SY][SX];
    __shared__ float s_Hz[SZ][SY][SX];

    // 2. 计算当前线程在 Global 中的基准坐标 (这是我要更新 E 的位置)
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tz = threadIdx.z;

    int gx = blockIdx.x * blockDim.x + tx;
    int gy = blockIdx.y * blockDim.y + ty;
    int gz = blockIdx.z * blockDim.z + tz;

    // 3. --- 关键步骤：协同加载 (Cooperative Loading) ---
    // 我们的 Block 有 32*4*4 = 512 个线程。
    // 但是 Shared Memory 有 35*6*6 = 1260 个数据要填满 (包含 Halo)。
    // 意味着每个线程要搬运约 2.5 个数据。我们用一个 while 循环来做。

    int tid_in_block = tz * (blockDim.y * blockDim.x) + ty * blockDim.x + tx; // 0 ~ 511
    int num_threads = blockDim.x * blockDim.y * blockDim.z; // 512
    int total_cells = SX * SY * SZ; // 1260

    // 这个循环保证填满 Shared Memory 的每一个角落
    for (int i = tid_in_block; i < total_cells; i += num_threads) {
        // A. 将线性索引 i 解码回 Shared Memory 的 3D 坐标 (lz, ly, lx)
        // 这里的步长用的是 Shared Memory 的尺寸
        int lz = i / (SX * SY);
        int rem = i % (SX * SY);
        int ly = rem / SX;
        int lx = rem % SX;

        // B. 计算这个 Local 坐标对应的 Global 坐标
        // 我们知道线程 (0,0,0) 对应 Local (1,1,1)
        // 所以 Local (0,0,0) 对应 Global 基准点偏移 (-1, -1, -1)
        // block_start_index 是 blockIdx * blockDim
        int global_load_x = (blockIdx.x * blockDim.x) + lx - 1; 
        int global_load_y = (blockIdx.y * blockDim.y) + ly - 1;
        int global_load_z = (blockIdx.z * blockDim.z) + lz - 1;

        // C. 边界检查 & 搬运
        // 必须确保 global_load 没跑出整个 N*N*N 的范围
        if (global_load_x >= 0 && global_load_x < N &&
            global_load_y >= 0 && global_load_y < N &&
            global_load_z >= 0 && global_load_z < N) 
        {
            // 计算 Global 线性索引 (用 N 做步长)
            int g_idx = global_load_z * N * N + global_load_y * N + global_load_x;
            
            // 搬运！从大宇宙 -> 小宇宙
            s_Hx[lz][ly][lx] = Hx[g_idx];
            s_Hy[lz][ly][lx] = Hy[g_idx];
            s_Hz[lz][ly][lx] = Hz[g_idx];
        } else {
            // 越界部分填 0 (边界条件 PEC)
            s_Hx[lz][ly][lx] = 0.0f;
            s_Hy[lz][ly][lx] = 0.0f;
            s_Hz[lz][ly][lx] = 0.0f;
        }
    }

    // 4. 必须同步！等待大家把 Shared Memory 填满
    __syncthreads();

    // 5. 计算 E 场
    // 只有在 Global 范围内的线程才需要计算
    // E 场更新从 index=1 开始，不能更新 index=0
    if (gx >= 1 && gx < N && gy >= 1 && gy < N && gz >= 1 && gz < N) {
        
        // 计算当前线程在 Shared Memory 里的坐标
        // 注意：因为我们做了填充，线程 (0,0,0) 对应 Shared (1,1,1)
        int lx = tx + 1;
        int ly = ty + 1;
        int lz = tz + 1;

        // 读取 Global Index (用于写回结果)
        int g_index = gz * N * N + gy * N + gx;

        // --- 核心公式 ---
        // 所有的 H 数据都从 s_H (Shared Memory) 读取
        // 步长问题完全消失，因为我们用 [lz][ly][lx] 访问
        
        // Ex = Ex + Ce * (dHz/dy - dHy/dz)
        // dHz/dy = Hz(x, y, z) - Hz(x, y-1, z)  <-- 对应 Shared[ly][lx] - Shared[ly-1][lx]
        float term1 = (s_Hz[lz][ly][lx] - s_Hz[lz][ly-1][lx]); 
        float term2 = (s_Hy[lz][ly][lx] - s_Hy[lz-1][ly][lx]);
        Ex[g_index] += Ce * (term1 - term2);

        // Ey = Ey + Ce * (dHx/dz - dHz/dx)
        term1 = (s_Hx[lz][ly][lx] - s_Hx[lz-1][ly][lx]);
        term2 = (s_Hz[lz][ly][lx] - s_Hz[lz][ly][lx-1]);
        Ey[g_index] += Ce * (term1 - term2);

        // Ez = Ez + Ce * (dHy/dx - dHx/dy)
        term1 = (s_Hy[lz][ly][lx] - s_Hy[lz][ly][lx-1]);
        term2 = (s_Hx[lz][ly][lx] - s_Hx[lz][ly-1][lx]);
        Ez[g_index] += Ce * (term1 - term2);
    }
}

// 宏定义 Shared Memory 的尺寸
// Block (32, 4, 4) -> 需要加载 (34, 6, 6)。
// 为了 Bank Conflict 优化，X 设为 35 (奇数)


__global__ void update_H_shared(
    const float* __restrict__ Ex, 
    const float* __restrict__ Ey, 
    const float* __restrict__ Ez,
    float* __restrict__ Hx, 
    float* __restrict__ Hy, 
    float* __restrict__ Hz,
    int N, float Ch) 
{
    // 1. 定义 Shared Memory
    // 我们需要 Ex, Ey, Ez 来算 H。
    // 警告：3 * 35 * 6 * 6 * 4 bytes ≈ 15 KB，没问题。
    __shared__ float s_Ex[SZ][SY][SX];
    __shared__ float s_Ey[SZ][SY][SX];
    __shared__ float s_Ez[SZ][SY][SX];

    // 2. 计算当前线程在 Global 中的基准坐标 (这是我要更新 E 的位置)
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tz = threadIdx.z;

    int gx = blockIdx.x * blockDim.x + tx;
    int gy = blockIdx.y * blockDim.y + ty;
    int gz = blockIdx.z * blockDim.z + tz;

    // 3. --- 关键步骤：协同加载 (Cooperative Loading) ---
    // 我们的 Block 有 32*4*4 = 512 个线程。
    // 但是 Shared Memory 有 35*6*6 = 1260 个数据要填满 (包含 Halo)。
    // 意味着每个线程要搬运约 2.5 个数据。我们用一个 while 循环来做。

    int tid_in_block = tz * (blockDim.y * blockDim.x) + ty * blockDim.x + tx; // 0 ~ 511
    int num_threads = blockDim.x * blockDim.y * blockDim.z; // 512
    int total_cells = SX * SY * SZ; // 1260

    // 这个循环保证填满 Shared Memory 的每一个角落
    for (int i = tid_in_block; i < total_cells; i += num_threads) {
        // A. 将线性索引 i 解码回 Shared Memory 的 3D 坐标 (lz, ly, lx)
        // 这里的步长用的是 Shared Memory 的尺寸
        int lz = i / (SX * SY);
        int rem = i % (SX * SY);
        int ly = rem / SX;
        int lx = rem % SX;

        // B. 计算这个 Local 坐标对应的 Global 坐标
        // 我们知道线程 (0,0,0) 对应 Local (1,1,1)
        // 所以 Local (0,0,0) 对应 Global 基准点偏移 (-1, -1, -1)
        // block_start_index 是 blockIdx * blockDim
        int global_load_x = (blockIdx.x * blockDim.x) + lx - 1; 
        int global_load_y = (blockIdx.y * blockDim.y) + ly - 1;
        int global_load_z = (blockIdx.z * blockDim.z) + lz - 1;

        // C. 边界检查 & 搬运
        // 必须确保 global_load 没跑出整个 N*N*N 的范围
        if (global_load_x >= 0 && global_load_x < N &&
            global_load_y >= 0 && global_load_y < N &&
            global_load_z >= 0 && global_load_z < N) 
        {
            // 计算 Global 线性索引 (用 N 做步长)
            int g_idx = global_load_z * N * N + global_load_y * N + global_load_x;
            
            // 搬运！从大宇宙 -> 小宇宙
            s_Ex[lz][ly][lx] = Ex[g_idx];
            s_Ey[lz][ly][lx] = Ey[g_idx];
            s_Ez[lz][ly][lx] = Ez[g_idx];
        } else {
            // 越界部分填 0 (边界条件 PEC)
            s_Ex[lz][ly][lx] = 0.0f;
            s_Ey[lz][ly][lx] = 0.0f;
            s_Ez[lz][ly][lx] = 0.0f;
        }
    }

    // 4. 必须同步！等待大家把 Shared Memory 填满
    __syncthreads();

    // 5. 计算H 场
    // 只有在 Global 范围内的线程才需要计算
    // H 场更新从 index=1 开始，不能更新 index=0
    if (gx >= 0 && gx <N-1 && gy >=0 && gy <N-1 && gz >= 0 && gz < N-1) {
        
        // 计算当前线程在 Shared Memory 里的坐标
        // 注意：因为我们做了填充，线程 (0,0,0) 对应 Shared (1,1,1)
        int lx = tx + 1;
        int ly = ty + 1;
        int lz = tz + 1;

        // 读取 Global Index (用于写回结果)
        int g_index = gz * N * N + gy * N + gx;

        // --- 核心公式 ---
        // 所有的 E 数据都从 s_E (Shared Memory) 读取
        // 步长问题完全消失，因为我们用 [lz][ly][lx] 访问
        
       
        float term1 = (s_Ez[lz][ly+1][lx] - s_Ez[lz][ly][lx]); 
        float term2 = (s_Ey[lz+1][ly][lx] - s_Ey[lz][ly][lx]);
        Hx[g_index] += Ch * (term1 - term2);

    
        term1 = (s_Ex[lz+1][ly][lx] - s_Ex[lz][ly][lx]);
        term2 = (s_Ez[lz][ly][lx+1] - s_Ez[lz][ly][lx]);
        Hy[g_index] += Ch * (term1 - term2);

        // Ez = Ez + Ce * (dHy/dx - dHx/dy)
        term1 = (s_Ey[lz][ly][lx+1] - s_Ey[lz][ly][lx]);
        term2 = (s_Ex[lz][ly+1][lx] - s_Ex[lz][ly][lx]);
        Hz[g_index] += Ch * (term1 - term2);
    }
}
// --- Kernel 6: SoA 版本的源激励 ---
__global__ void inject_source_soa(float* __restrict__ Ez, int N, int t) {
    int cx = N / 2;
    int cy = N / 2;
    int cz = N / 2;
    int index = cz * N * N + cy * N + cx;

    float t0 = 40.0f;
    float spread = 12.0f;
    float pulse = expf(-powf((float)t - t0, 2.0f) / (2.0f * powf(spread, 2.0f)));

    Ez[index] += pulse;
}

void run_simulation_soa(int N, int steps, double res) {
    double dt = res / (C0 * sqrt(3.0)) * 0.99;
    float Ch = (float)(dt / (MU0 * res));
    float Ce = (float)(dt / (EPS0 * res));

    size_t field_size = N * N * N * sizeof(float);
    
    grid_soa h_grid_struct;

    CHECK(cudaMalloc((void**)&h_grid_struct.Ex, field_size));
    CHECK(cudaMalloc((void**)&h_grid_struct.Ey, field_size));
    CHECK(cudaMalloc((void**)&h_grid_struct.Ez, field_size));
    CHECK(cudaMalloc((void**)&h_grid_struct.Hx, field_size));
    CHECK(cudaMalloc((void**)&h_grid_struct.Hy, field_size));
    CHECK(cudaMalloc((void**)&h_grid_struct.Hz, field_size));

    CHECK(cudaMemset(h_grid_struct.Ex, 0, field_size));
    CHECK(cudaMemset(h_grid_struct.Ey, 0, field_size));
    CHECK(cudaMemset(h_grid_struct.Ez, 0, field_size));
    CHECK(cudaMemset(h_grid_struct.Hx, 0, field_size));
    CHECK(cudaMemset(h_grid_struct.Hy, 0, field_size));
    CHECK(cudaMemset(h_grid_struct.Hz, 0, field_size));

    // 保持你优化后的 Block 配置 (X轴连续)
    dim3 threadsPerBlock(32, 4, 4);
    dim3 numBlocks((N + threadsPerBlock.x - 1) / threadsPerBlock.x,
                   (N + threadsPerBlock.y - 1) / threadsPerBlock.y,
                   (N + threadsPerBlock.z - 1) / threadsPerBlock.z);

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));

    for (int t = 0; t < steps; ++t) {
        // 修改点：直接传递展开的指针
        update_H_shared<<<numBlocks, threadsPerBlock>>>(
            h_grid_struct.Ex, h_grid_struct.Ey, h_grid_struct.Ez,
            h_grid_struct.Hx, h_grid_struct.Hy, h_grid_struct.Hz,
            N, Ch);
        
        update_E_shared<<<numBlocks, threadsPerBlock>>>(
            h_grid_struct.Ex, h_grid_struct.Ey, h_grid_struct.Ez,
            h_grid_struct.Hx, h_grid_struct.Hy, h_grid_struct.Hz,
            N, Ce);
        
        inject_source_soa<<<1, 1>>>(h_grid_struct.Ez, N, t);
    }

    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    std::cout << "SoA Simulation (shared memory) (" << N << "^3 grid, " << steps << " steps): " 
              << milliseconds << " ms" << std::endl;

    CHECK(cudaFree(h_grid_struct.Ex));
    CHECK(cudaFree(h_grid_struct.Ey));
    CHECK(cudaFree(h_grid_struct.Ez));
    CHECK(cudaFree(h_grid_struct.Hx));
    CHECK(cudaFree(h_grid_struct.Hy));
    CHECK(cudaFree(h_grid_struct.Hz));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
}


int main() {
   // int N = 100;    // 100^3 网格
    double res = 1e-3; 
  //  int steps = 1000; // 迭代 1000 次，让性能差异更明显

    std::cout << "--- Starting Comparison ---" << std::endl;

    // 1. 运行 AoS 版本
    // 为了公平对比，这里也需要正确分配 dummy_ptr (虽然 AoS 内部分配了)
    // 但原函数 run_simulation 内部只分配了 device 端，所以传 nullptr 进去是安全的
    

    // 2. 运行 SoA 版本
    run_simulation_soa(NN, Steps, res);

    return 0;
}