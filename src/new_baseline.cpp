#include <iostream>
#include <vector>
#include <memory>
#include <algorithm>
#include <chrono>
#define N_size 5000
#define Step_size 500
class HeatGrid {
    int size;
    std::unique_ptr<double[]> data; // 内存连续的王者

public:
    HeatGrid(int N) : size(N) {
        data = std::make_unique<double[]>(N * N);
        std::fill(data.get(), data.get() + N * N, 0.0);
    }

    // Row-Major layout: y * size + x
    // inline 让编译器直接把代码嵌入调用处，减少函数跳转开销
    inline double& at(int x, int y) { return data[y * size + x]; }
    inline const double& at(int x, int y) const { return data[y * size + x]; }

    int getSize() const { return size; }
    
    void swap(HeatGrid& other) {
        std::swap(data, other.data);
    }
};

void update(const HeatGrid& old_g, HeatGrid& new_g) {
  //  int N = old_g.getSize();
//     for (int y = 1; y < N - 1; ++y) {
//         for (int x = 1; x < N - 1; ++x) {
//             // 此时的数据读取是线性的，极大地利用了 Cache Line
//             new_g.at(x, y) = 0.25 * (old_g.at(x, y-1) + old_g.at(x, y+1) + 
//                                      old_g.at(x-1, y) + old_g.at(x+1, y));
//         }
//     }
// }

int N = old_g.getSize();
    
    // 这种写法被称为 "Pointer Hoisting" (指针提升)
    // 我们不再在内部循环里做乘法，而是直接操作指针
    for (int y = 1; y < N - 1; ++y) {
        // 提前算出这一行、上一行、下一行的指针首地址
        // at(0, y) 等价于 &data[y * N]
        const double* row_up   = &old_g.at(0, y - 1);
        const double* row_curr = &old_g.at(0, y);
        const double* row_down = &old_g.at(0, y + 1);
        double* row_new        = &new_g.at(0, y);

        for (int x = 1; x < N - 1; ++x) {
            // 现在全是简单的指针偏移，没有任何乘法运算！
            // 且内存访问模式极度显式，编译器极其容易生成 SIMD 指令
            row_new[x] = 0.25 * (row_up[x] + row_down[x] + 
                                 row_curr[x - 1] + row_curr[x + 1]);
        }
    }
}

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

    HeatGrid grid_a(N);
    HeatGrid grid_b(N);

    grid_a.at(N/2, N/2) = 1000.0;

    std::cout << "V2:Running Memory Optimized ..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < STEPS; ++i) {
        if (i % 2 == 0) update(grid_a, grid_b);
        else update(grid_b, grid_a);
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;

    double center_temp = (STEPS % 2 == 0) ? grid_a.at(N/2, N/2) : grid_b.at(N/2, N/2);

    std::cout << "Time: " << diff.count() << " s" << std::endl;
    std::cout << "Center Temp: " << center_temp << " (Check)" << std::endl;

    return 0;
}