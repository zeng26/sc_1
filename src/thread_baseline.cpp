#include <iostream>
#include <vector>
#include <memory>
#include <algorithm>
#include <chrono>
#include <thread> // 多线程头文件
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
    int getSize() const { return size; }
    void swap(HeatGrid& other) { std::swap(data, other.data); }
};

// 核心改动：只更新指定的行区间 [start_y, end_y)
void update_block(const HeatGrid& old_g, HeatGrid& new_g, int start_y, int end_y) {
    int N = old_g.getSize();
    for (int y = start_y; y < end_y; ++y) {
        for (int x = 1; x < N - 1; ++x) {
            new_g.at(x, y) = 0.25 * (old_g.at(x, y-1) + old_g.at(x, y+1) + 
                                     old_g.at(x-1, y) + old_g.at(x+1, y));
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
     grid_a.at(N/2, N/2) = 1000.0;
    HeatGrid grid_b(N);

    // 自动检测你的 CPU 核心数
    unsigned int n_threads = std::thread::hardware_concurrency();
    // 防止检测失败，保底用 4 线程
    if (n_threads == 0) n_threads = 4; 
   // std::cout<<"thread_num = "<<n_threads<<std::endl;
    std::vector<std::thread> threads;
    int chunk_size = N / n_threads;

    std::cout << "V4:Running thread Version (" << n_threads << " threads)..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < STEPS; ++i) {
        HeatGrid& src = (i % 2 == 0) ? grid_a : grid_b;
        HeatGrid& dst = (i % 2 == 0) ? grid_b : grid_a;

        threads.clear();

        // 任务分发 (Fork)
        for (unsigned int t = 0; t < n_threads; ++t) {
            int start_y = (t == 0) ? 1 : t * chunk_size;
            // 最后一个线程负责处理剩下的所有行
            int end_y = (t == n_threads - 1) ? N - 1 : (t + 1) * chunk_size;

            threads.emplace_back([&, start_y, end_y]() {
                update_block(src, dst, start_y, end_y);
            });
        }

        // 线程同步 (Join) - 必须等所有块都算完，才能进下一步
        for (auto& t : threads) {
            t.join();
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;

    double center_temp = (STEPS % 2 == 0) ? grid_a.at(N/2, N/2) : grid_b.at(N/2, N/2);

    std::cout << "Time: " << diff.count() << " s" << std::endl;
    std::cout << "Center Temp: " << center_temp << " (Check)" << std::endl;
    
    return 0;
}