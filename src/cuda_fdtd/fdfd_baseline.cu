#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>



// --- 物理常数 ---
const double C0 = 299792458.0;
const double MU0 = 4.0 * M_PI * 1e-7;
const double EPS0 = 8.8541878e-12;
const double PI = 3.14159265358979323846;\
 double Ch = 0.0;
 double Ce = 0.0;

#define CHECK(call)\
do\
{\
    const cudaError_t error=call;\
    if(error!=cudaSuccess)\
    {\
        printf("Error:%s:%d, ",__FILE__,__LINE__);\
        printf("code:%d, reason:%s\n",error,cudaGetErrorString(error));\
            exit(1) ;\
    }\
}while(0)

struct grid_aos{
float   EX,Ey,Ez;
float   Hx,Hy,Hz;   
};
struct grid_soa{
    float *Ex;
    float *Ey;
    float *Ez;
    float *Hx;
    float *Hy;
    float *Hz;
};


__global__ void  update_filed_aos(grid_aos *grid_in,int N){
    int idx=blockIdx.x * blockDim.x + threadIdx.x;
    int idy=blockIdx.y * blockDim.y + threadIdx.y;
    int idz=blockIdx.z * blockDim.z + threadIdx.z;
    int index= idz * N * N + idy * N + idx;
    if (idx >= N || idy >= N) return;
    if(idx>0&&idx<N-1 && idy>0&&idy<N-1 &&idz>0&& idz<N-1){
        //更新H
        grid_in[index].Hx -= Ch * ((grid_in[(idz)* N * N + (idy + 1) * N + idx].Ez - grid_in[index].Ez) - (grid_in[(idz + 1) * N * N + idy * N + idx].Ey - grid_in[index].Ey));
        grid_in[index].Hy -= Ch * ((grid_in[(idz + 1) * N * N + idy * N + idx].Ex - grid_in[index].Ex) - (grid_in[idz * N * N + idy * N + (idx + 1)].Ez - grid_in[index].Ez));
        grid_in[index].Hz -= Ch * ((grid_in[idz * N * N + idy * N + (idx + 1)].Ey - grid_in[index].Ey) - (grid_in[(idz)* N * N + (idy + 1) * N + idx].Ex - grid_in[index].Ex));
        __syncthreads();
        //更新E
        grid_in[index].Ex += Ce * ((grid_in[index].Hz - grid_in[(idz)* N * N + (idy - 1) * N + idx].Hz) - (grid_in[index].Hy - grid_in[(idz - 1) * N * N + idy * N + idx].Hy));
        grid_in[index].Ey += Ce * ((grid_in[index].Hx - grid_in[(idz - 1) * N * N + idy * N + idx].Hx) - (grid_in[index].Hz - grid_in[idz * N * N + idy * N + (idx - 1)].Hz));
        grid_in[index].Ez += Ce * ((grid_in[index].Hy - grid_in[idz * N * N + idy * N + (idx - 1)].Hy) - (grid_in[index].Hx - grid_in[(idz)* N * N + (idy - 1) * N + idx].Hx));
    }
 


}


    void run_simulation(*gird_aos grid, int N, int steps,double res) {
        double dt = res / (C0 * sqrt(3.0)) * 0.99;
        Ch = dt / (MU0 * dx);
        Ce = dt / (EPS0 * dx);
        *grid_aos d_B_grid;
        *grid_soa d_A_grid;
        size_t size = N * N * N * sizeof(grid_aos);
        CHECK(cudaMalloc((void**)&d_A_grid, size));
        CHECK(cudaMemcpy(d_A_grid, grid, size, cudaMemcpyHostToDevice));
        dim3 threadsPerBlock(8, 8, 8);
        dim3 numBlocks((N + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (N + threadsPerBlock.y - 1) / threadsPerBlock.y,
                       (N + threadsPerBlock.z - 1) / threadsPerBlock.z);
     cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start));
        for (int t = 0; t < steps; ++t) {
            update_filed_aos<<<numBlocks, threadsPerBlock>>>(d_A_grid,N);
            CHECK(cudaDeviceSynchronize());
        }
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float milliseconds = 0;
        CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
        std::cout << "CUDA Simulation Time: " << milliseconds / 1000.0 << " s" << std::endl;    

        CHECK(cudaMemcpy(grid, d_A_grid, size, cudaMemcpyDeviceToHost));
        CHECK(cudaFree(d_A_grid));
        CHECK(cudaFree(d_B_grid));
        CHECK(cudaEventDestroy(start));
        CHECK(cudaEventDestroy(stop));

        // CUDA 内存分配和数据传输代码
        // 核函数调用代码
        // 结果传回主机代码

    }

int main() {
    // 注意：3D 网格如果不压缩，内存占用很大
    // 100^3 = 100万网格点。每个点6个分量(double) = 100W * 6 * 8B = 48MB (很轻松)
    // 400^3 = 6400万点 * 48B = 3GB (如果你只有8G内存，电脑会卡)
    int N = 100; 
    double res = 1e-3; // 1mm
    size_t total = (size_t)N * N * N;
    int steps = 100; // 时间步数
    *grid_aos grid = new grid_aos[total];
    run_simulation(grid, N, steps,res);
    delete[] grid;
   
    return 0;
}