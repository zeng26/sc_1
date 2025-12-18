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
    double* data; 

public:
    HeatGrid(int N) : size(N) {
        data = new double[(size_t)N * N];

        // 【关键】并行初始化，抢占本地内存 (NUMA Optimization)
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < (long long)N * N; ++i) {
            data[i] = 0.0;
        }
    }

    ~HeatGrid() { delete[] data; }

    inline double* row(int y) { return &data[y * size]; }
    
    void setSource(int x, int y, double val) {
        data[y * size + x] = val;
    }
    
    double get(int x, int y) { return data[y * size + x]; }
};

int main(int argc, char* argv[]) {
     int N = N_size;
     int STEPS = Step_size;
     int THREADS=1;
    if (argc > 1) {
        N = std::atoi(argv[1]); // 把字符串转成整数
    }
    if (argc > 2) {
        STEPS = std::atoi(argv[2]);
    }
    if (argc > 3) {
        THREADS = std::atoi(argv[3]);
    }

    // 此时构造函数内部会并行运行
    HeatGrid grid_a(N); 
    HeatGrid grid_b(N);
    grid_a.setSource(N/2, N/2, 1000.0);

    std::cout << "V3:Running OpenMP Final " << std::endl;
    std::cout << "Threads: " << omp_get_max_threads() << std::endl;

    auto start = std::chrono::high_resolution_clock::now();

    #pragma omp parallel default(none) shared(grid_a, grid_b, N, STEPS)
    {
        for (int i = 0; i < STEPS; ++i) {
            HeatGrid& src = (i % 2 == 0) ? grid_a : grid_b;
            HeatGrid& dst = (i % 2 == 0) ? grid_b : grid_a;

            // schedule(static) 必须与构造函数一致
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
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;

    double center_temp = (STEPS % 2 == 0) ? *(grid_a.row(N/2)+ N/2) : *(grid_b.row(N/2)+ N/2);

    std::cout << "Time: " << diff.count() << " s" << std::endl;
    std::cout << "Center Temp: " << center_temp << " (Check)" << std::endl;
    return 0;
}