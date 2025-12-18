#include <iostream>
#include <vector>
#include <memory>
#include <algorithm>
#include <chrono>
#include <omp.h>

#define N_size 5000
#define Step_size 500

class HeatGrid {
    int size;
    std::unique_ptr<double[]> data;
public:
    HeatGrid(int N) : size(N) {
        data = std::make_unique<double[]>(N * N);
        std::fill(data.get(), data.get() + N * N, 0.0);
    }
    inline double& at(int x, int y) { return data[y * size + x]; }
    inline const double& at(int x, int y) const { return data[y * size + x]; }
    inline double* row(int y) { return &data[y * size]; } // 获取行指针
    inline const double* row(int y) const { return &data[y * size]; }
    int getSize() const { return size; }
};

int main() {
    const int N = N_size;
    const int STEPS = Step_size;

    HeatGrid grid_a(N); grid_a.at(N/2, N/2) = 1000.0;
    HeatGrid grid_b(N);

    std::cout << "Running OpenMP Optimized (Persistent Threads)..." << std::endl;
    // 建议：如果是内存密集型，限制线程数通常比用满所有核更快
    // 你可以尝试手动把这里改成 4 或 8 试试
    int max_threads = omp_get_max_threads();
    std::cout << "Threads: " << max_threads << std::endl;

    auto start = std::chrono::high_resolution_clock::now();

    // ============================================================
    // 核心优化：Parallel Region 包在最外面！
    // 线程在这里创建一次，直到整个大括号结束才销毁
    // ============================================================
    #pragma omp parallel default(none) shared(grid_a, grid_b, N, STEPS)
    {
        for (int i = 0; i < STEPS; ++i) {
            // 在并行区域内部，所有线程都能看到 i，知道该读谁写谁
            HeatGrid& src = (i % 2 == 0) ? grid_a : grid_b;
            HeatGrid& dst = (i % 2 == 0) ? grid_b : grid_a;

            // #pragma omp for
            // 这里的 for 循环会被切分给当前线程组
            // 注意：不要再加 parallel 关键字，因为已经在一个 parallel 区域里了
            #pragma omp for schedule(static)
            for (int y = 1; y < N - 1; ++y) {
                const double* row_up   = src.row(y - 1);
                const double* row_curr = src.row(y);
                const double* row_down = src.row(y + 1);
                double* row_new        = dst.row(y);
                #pragma omp simd 
                for (int x = 1; x < N - 1; ++x) {
                    row_new[x] = 0.25 * (row_up[x] + row_down[x] + 
                                         row_curr[x - 1] + row_curr[x + 1]);
                }
            }
            // 重点：omp for 结束时，默认有一个隐式的 barrier (屏障)
            // 所有线程都会在这里通过 sync，确保这一步算完，才进入 i+1 步
            // 所以这里不需要手动写 barrier
        }
    } 
    // Parallel 结束

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;

    double center_temp = (STEPS % 2 == 0) ? grid_a.at(N/2, N/2) : grid_b.at(N/2, N/2);

    std::cout << "Time: " << diff.count() << " s" << std::endl;
    std::cout << "Center Temp: " << center_temp << " (Check)" << std::endl;
    
    return 0;
}