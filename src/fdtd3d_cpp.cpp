#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <omp.h> // 确保编译器支持 OpenMP (-fopenmp)

// --- 物理常数 ---
const double C0 = 299792458.0;
const double MU0 = 4.0 * M_PI * 1e-7;
const double EPS0 = 8.8541878e-12;

class FDTD_3D {
public:
    int Nx, Ny, Nz;
    double dx, dy, dz;
    double dt;

    // 6 个场分量 (Flattened 1D arrays)
    std::vector<double> Ex, Ey, Ez;
    std::vector<double> Hx, Hy, Hz;

    // 更新系数
    double Ch, Ce;

    FDTD_3D(int nx, int ny, int nz, double mesh_size) 
        : Nx(nx), Ny(ny), Nz(nz), dx(mesh_size), dy(mesh_size), dz(mesh_size) 
    {
        size_t total = (size_t)Nx * Ny * Nz;
        
        // 分配内存
        Ex.resize(total, 0.0); Ey.resize(total, 0.0); Ez.resize(total, 0.0);
        Hx.resize(total, 0.0); Hy.resize(total, 0.0); Hz.resize(total, 0.0);

        // 3D 稳定性条件: dt <= dx / (c * sqrt(3))
        dt = dx / (C0 * sqrt(3.0)) * 0.99;

        Ch = dt / (MU0 * dx);
        Ce = dt / (EPS0 * dx);

        std::cout << "3D Grid Init: " << Nx << "x" << Ny << "x" << Nz 
                  << " (Total: " << total / 1e6 << " M cells)" << std::endl;
    }

    // 3D 索引映射 (z, y, x) 顺序，利于 Z 轴循环的内存连续性
    inline size_t idx(int i, int j, int k) const {
        return (size_t)k * (Nx * Ny) + (size_t)j * Nx + i;
    }

    void update(int step) {
        
        // === Step 1: 更新磁场 H (根据 E 的旋度) ===
        // 循环范围：避免 +1 越界，所以上限是 N-1
        #pragma omp parallel for collapse(2) // 多重循环并行
        for (int k = 0; k < Nz - 1; ++k) {
            for (int j = 0; j < Ny - 1; ++j) {
                for (int i = 0; i < Nx - 1; ++i) {
                    
                    size_t id = idx(i, j, k);
                    
                    // 预计算邻居索引，避免重复计算
                    size_t id_ip1 = idx(i + 1, j, k); // i+1
                    size_t id_jp1 = idx(i, j + 1, k); // j+1
                    size_t id_kp1 = idx(i, j, k + 1); // k+1

                    // Hx = Hx - Ch * (dEz/dy - dEy/dz)
                    Hx[id] -= Ch * ((Ez[id_jp1] - Ez[id]) - (Ey[id_kp1] - Ey[id]));

                    // Hy = Hy - Ch * (dEx/dz - dEz/dx)
                    Hy[id] -= Ch * ((Ex[id_kp1] - Ex[id]) - (Ez[id_ip1] - Ez[id]));

                    // Hz = Hz - Ch * (dEy/dx - dEx/dy)
                    Hz[id] -= Ch * ((Ey[id_ip1] - Ey[id]) - (Ex[id_jp1] - Ex[id]));
                }
            }
        }

        // === Step 2: 更新电场 E (根据 H 的旋度) ===
        // 循环范围：需要 -1 索引，所以从 1 开始
        #pragma omp parallel for collapse(2)
        for (int k = 1; k < Nz; ++k) {
            for (int j = 1; j < Ny; ++j) {
                for (int i = 1; i < Nx; ++i) {
                    
                    size_t id = idx(i, j, k);
                    
                    size_t id_im1 = idx(i - 1, j, k); // i-1
                    size_t id_jm1 = idx(i, j - 1, k); // j-1
                    size_t id_km1 = idx(i, j, k - 1); // k-1

                    // Ex = Ex + Ce * (dHz/dy - dHy/dz)
                    Ex[id] += Ce * ((Hz[id] - Hz[id_jm1]) - (Hy[id] - Hy[id_km1]));

                    // Ey = Ey + Ce * (dHx/dz - dHz/dx)
                    Ey[id] += Ce * ((Hx[id] - Hx[id_km1]) - (Hz[id] - Hz[id_im1]));

                    // Ez = Ez + Ce * (dHy/dx - dHx/dy)
                    Ez[id] += Ce * ((Hy[id] - Hy[id_im1]) - (Hx[id] - Hx[id_jm1]));
                }
            }
        }

        // === Step 3: 添加源 (Hard Source / Soft Source) ===
        // 在中心点加一个 Ez 极化的偶极子源
        double freq = 1.0e9; // 1GHz
        double val = sin(2.0 * M_PI * freq * step * dt);
        
        // Soft Source (叠加)
        size_t source_idx = idx(Nx/2, Ny/2, Nz/2);
        Ez[source_idx] += val;
    }
};

int main() {
    // 注意：3D 网格如果不压缩，内存占用很大
    // 100^3 = 100万网格点。每个点6个分量(double) = 100W * 6 * 8B = 48MB (很轻松)
    // 400^3 = 6400万点 * 48B = 3GB (如果你只有8G内存，电脑会卡)
    int N = 100; 
    double res = 1e-3; // 1mm

    FDTD_3D sim(N, N, N, res);

    std::cout << "开始 3D 仿真..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    for (int t = 0; t < 1000; ++t) {
        sim.update(t);
        if(t % 100 == 0) std::cout << "Step " << t << " done." << std::endl;
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;
    std::cout << "Time: " << diff.count() << " s" << std::endl;
    
    // 简单的验证：输出一下源点附近的场值
    size_t probe = sim.idx(N/2 + 5, N/2, N/2);
    std::cout << "Probe Ez value: " << sim.Ez[probe] << std::endl;

    return 0;
}