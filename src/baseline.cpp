#include <iostream>
#include <vector>
#include <chrono>
#include <numeric>
#define N_size 2032
#define Step_size 500
// 痛点：嵌套 vector，内存不连续
using Grid = std::vector<std::vector<double>>;

void update(const Grid& old_g, Grid& new_g) {
    int N = old_g.size();
    // 这里的嵌套循环逻辑虽对，但对 CPU 缓存极不友好
    for (int y = 1; y < N - 1; ++y) {
        for (int x = 1; x < N - 1; ++x) {
            new_g[y][x] = 0.25 * (old_g[y-1][x] + old_g[y+1][x] + 
                                  old_g[y][x-1] + old_g[y][x+1]);
        }
    }
}

int main() {
    const int N = N_size;
    const int STEPS = Step_size;

    // 初始化：分配过程就会产生大量内存碎片
    Grid grid_a(N, std::vector<double>(N, 0.0));
    Grid grid_b(N, std::vector<double>(N, 0.0));

    // 初始热源：中间放个火炉
    grid_a[N/2][N/2] = 1000.0;
    
    std::cout << "Running Baseline (Naive Vector)..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < STEPS; ++i) {
        if (i % 2 == 0) update(grid_a, grid_b);
        else update(grid_b, grid_a);
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;

    // 验证结果（计算中心点温度，确保没算错）
    double center_temp = (STEPS % 2 == 0) ? grid_a[N/2][N/2] : grid_b[N/2][N/2];
    
    std::cout << "Time: " << diff.count() << " s" << std::endl;
    std::cout << "Center Temp: " << center_temp << " (Check)" << std::endl;
    
    return 0;
}