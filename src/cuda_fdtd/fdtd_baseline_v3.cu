#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#include <stdio.h>
#define NN 200
#define Steps 500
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

// AoS 结构体
struct grid_aos {
    float Ex, Ey, Ez;
    float Hx, Hy, Hz;
};
struct grid_soa {
    float *Ex, *Ey, *Ez;
    float *Hx, *Hy, *Hz;
};

// --- Kernel 1: 更新 H 场 ---
__global__ void update_H_aos(grid_aos *grid, int N, float Ch) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;
    int index = idz * N * N + idy * N + idx;

    // 边界检查：注意 FDTD 的 H 场更新通常需要访问 idx+1，所以范围要控制好
    if (idx >= N - 1 || idy >= N - 1 || idz >= N - 1) return;

    // Hx 更新依赖: (Ez_y+1 - Ez) - (Ey_z+1 - Ey)
    float ex = grid[index].Ex;
    float ey = grid[index].Ey;
    float ez = grid[index].Ez;

    // 预读取邻居，减少显存延迟（虽然在 AoS 里还是很难受）
    float ey_z_plus = grid[(idz + 1) * N * N + idy * N + idx].Ey;
    float ez_y_plus = grid[idz * N * N + (idy + 1) * N + idx].Ez;
    float ex_z_plus = grid[(idz + 1) * N * N + idy * N + idx].Ex;
    float ez_x_plus = grid[idz * N * N + idy * N + (idx + 1)].Ez;
    float ex_y_plus = grid[idz * N * N + (idy + 1) * N + idx].Ex;
    float ey_x_plus = grid[idz * N * N + idy * N + (idx + 1)].Ey;

    grid[index].Hx -= Ch * ((ez_y_plus - ez) - (ey_z_plus - ey));
    grid[index].Hy -= Ch * ((ex_z_plus - ex) - (ez_x_plus - ez));
    grid[index].Hz -= Ch * ((ey_x_plus - ey) - (ex_y_plus - ex));
}

// --- Kernel 2: 更新 E 场 ---
__global__ void update_E_aos(grid_aos *grid, int N, float Ce) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;
    int index = idz * N * N + idy * N + idx;

    // E 场更新通常从 idx=1 开始，依赖 idx-1
    if (idx < 1 || idx >= N || idy < 1 || idy >= N || idz < 1 || idz >= N) return;
    
    float hx = grid[index].Hx;
    float hy = grid[index].Hy;
    float hz = grid[index].Hz;

    float hz_y_minus = grid[idz * N * N + (idy - 1) * N + idx].Hz;
    float hy_z_minus = grid[(idz - 1) * N * N + idy * N + idx].Hy;
    float hx_z_minus = grid[(idz - 1) * N * N + idy * N + idx].Hx;
    float hz_x_minus = grid[idz * N * N + idy * N + (idx - 1)].Hz;
    float hy_x_minus = grid[idz * N * N + idy * N + (idx - 1)].Hy;
    float hx_y_minus = grid[idz * N * N + (idy - 1) * N + idx].Hx;

    grid[index].Ex += Ce * ((hz - hz_y_minus) - (hy - hy_z_minus));
    grid[index].Ey += Ce * ((hx - hx_z_minus) - (hz - hz_x_minus));
    grid[index].Ez += Ce * ((hy - hy_x_minus) - (hx - hx_y_minus));
}

// --- Kernel 3: 添加高斯脉冲源 ---
__global__ void inject_source(grid_aos *grid, int N, int t) {
    // 这是一个只运行一次的 Kernel，只处理中心点
    int cx = N / 2;
    int cy = N / 2;
    int cz = N / 2;
    int index = cz * N * N + cy * N + cx;

    // 高斯脉冲参数
    float t0 = 40.0f;
    float spread = 12.0f;
    float pulse = expf(-powf((float)t - t0, 2.0f) / (2.0f * powf(spread, 2.0f)));

    // 软源：叠加到 Ez 分量上
    grid[index].Ez += pulse; 
}

void run_simulation(grid_aos *h_grid, int N, int steps, double res) {
    // 物理量计算
    double dt = res / (C0 * sqrt(3.0)) * 0.99; // 满足 CFL 条件
    float Ch = (float)(dt / (MU0 * res));
    float Ce = (float)(dt / (EPS0 * res));

    size_t size = N * N * N * sizeof(grid_aos);
    grid_aos *d_grid;

    CHECK(cudaMalloc((void**)&d_grid, size));
    // 初始化显存为 0 (这一步很重要，否则全是随机数)
    CHECK(cudaMemset(d_grid, 0, size));

    // 定义 Block 和 Grid
    dim3 threadsPerBlock(8, 8, 8); // 512 线程
    dim3 numBlocks((N + threadsPerBlock.x - 1) / threadsPerBlock.x,
                   (N + threadsPerBlock.y - 1) / threadsPerBlock.y,
                   (N + threadsPerBlock.z - 1) / threadsPerBlock.z);

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    
    CHECK(cudaEventRecord(start));

    // --- 主时间步循环 ---
    for (int t = 0; t < steps; ++t) {
        // 1. 更新 H 场
        update_H_aos<<<numBlocks, threadsPerBlock>>>(d_grid, N, Ch);
        
        // 2. 更新 E 场
        update_E_aos<<<numBlocks, threadsPerBlock>>>(d_grid, N, Ce);
        
        // 3. 添加源 (只启动 1 个线程)
        inject_source<<<1, 1>>>(d_grid, N, t);
    }
    
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    std::cout << "AoS Simulation (" << N << "^3 grid, " << steps << " steps): " 
              << milliseconds << " ms" << std::endl;

    // 如果需要验证结果，可以拷贝回来打印中心点的值
    // CHECK(cudaMemcpy(h_grid, d_grid, size, cudaMemcpyDeviceToHost));
    
    CHECK(cudaFree(d_grid));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
}
// --- Kernel 4: SoA 版本的 H 场更新 ---
__global__ void update_H_soa( 
    const float* __restrict__ Ex, 
    const float* __restrict__ Ey, 
    const float* __restrict__ Ez,
    float* __restrict__ Hx, 
    float* __restrict__ Hy, 
    float* __restrict__ Hz,
    int N, float Ch) {
      int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;
    int index = idz * N * N + idy * N + idx;

    if (idx >= N - 1 || idy >= N - 1 || idz >= N - 1) return;

    int idx_y_plus = idz * N * N + (idy + 1) * N + idx;
    int idx_z_plus = (idz + 1) * N * N + idy * N + idx;
    int idx_x_plus = index + 1;

    // 直接通过指针访问，编译器会尝试使用 Read-Only Cache 加载 Ex, Ey, Ez
    float ex = Ex[index];
    float ey = Ey[index];
    float ez = Ez[index];

    Hx[index] -= Ch * ((Ez[idx_y_plus] - ez) - (Ey[idx_z_plus] - ey));
    Hy[index] -= Ch * ((Ex[idx_z_plus] - ex) - (Ez[idx_x_plus] - ez));
    Hz[index] -= Ch * ((Ey[idx_x_plus] - ey) - (Ex[idx_y_plus] - ex));

}

// --- Kernel 5: SoA 版本的 E 场更新 ---
__global__ void update_E_soa(
    float* __restrict__ Ex, 
    float* __restrict__ Ey, 
    float* __restrict__ Ez,
    const float* __restrict__ Hx, 
    const float* __restrict__ Hy, 
    const float* __restrict__ Hz,
    int N, float Ce) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;
    int index = idz * N * N + idy * N + idx;

    if (idx < 1 || idx >= N || idy < 1 || idy >= N || idz < 1 || idz >= N) return;

    int idx_y_minus = idz * N * N + (idy - 1) * N + idx;
    int idx_z_minus = (idz - 1) * N * N + idy * N + idx;
    int idx_x_minus = index - 1;

    float hx = Hx[index];
    float hy = Hy[index];
    float hz = Hz[index];

    Ex[index] += Ce * ((hz - Hz[idx_y_minus]) - (hy - Hy[idx_z_minus]));
    Ey[index] += Ce * ((hx - Hx[idx_z_minus]) - (hz - Hz[idx_x_minus]));
    Ez[index] += Ce * ((hy - Hy[idx_x_minus]) - (hx - Hx[idx_y_minus]));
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
        update_H_soa<<<numBlocks, threadsPerBlock>>>(
            h_grid_struct.Ex, h_grid_struct.Ey, h_grid_struct.Ez,
            h_grid_struct.Hx, h_grid_struct.Hy, h_grid_struct.Hz,
            N, Ch);
        
        update_E_soa<<<numBlocks, threadsPerBlock>>>(
            h_grid_struct.Ex, h_grid_struct.Ey, h_grid_struct.Ez,
            h_grid_struct.Hx, h_grid_struct.Hy, h_grid_struct.Hz,
            N, Ce);
        
        inject_source_soa<<<1, 1>>>(h_grid_struct.Ez, N, t);
    }

    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    std::cout << "SoA Simulation (Restrict Optimized) (" << N << "^3 grid, " << steps << " steps): " 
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
  //  int N = 100;    // 100^3 网格
    double res = 1e-3; 
  //  int steps = 1000; // 迭代 1000 次，让性能差异更明显

    std::cout << "--- Starting Comparison ---" << std::endl;

    // 1. 运行 AoS 版本
    // 为了公平对比，这里也需要正确分配 dummy_ptr (虽然 AoS 内部分配了)
    // 但原函数 run_simulation 内部只分配了 device 端，所以传 nullptr 进去是安全的
    grid_aos *dummy_ptr = nullptr;
    run_simulation(dummy_ptr, NN, Steps, res);

    // 2. 运行 SoA 版本
    run_simulation_soa(NN, Steps, res);

    return 0;
}