#include <iostream>
#include <vector>
#include <queue>
#include <memory>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <future>
#include <functional>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <omp.h>
#define N_size 5000
#define Step_size 500
// ==========================================
// 1. 你的 ThreadPool 实现 (稍作整理)
// ==========================================
class Threadpool {
public:
    Threadpool(size_t size);
    template<class T, class ...Args>
    auto enque(T&& f, Args&& ...args) -> std::future<typename std::result_of<T(Args...)>::type>;
    ~Threadpool();
private:
    std::vector<std::thread> worker;
    std::queue<std::function<void()>> tasks;
    std::mutex mux;
    std::condition_variable condition;
    bool stop;
};

Threadpool::Threadpool(size_t size) : stop(false) {
    for (size_t i = 0; i < size; i++) {
        worker.emplace_back([this] {
            for (;;) {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> lock(mux);
                    this->condition.wait(lock, [this] {
                        return this->stop || !this->tasks.empty();
                    });
                    if (this->stop && this->tasks.empty()) return;
                    task = std::move(this->tasks.front());
                    this->tasks.pop();
                }
                task();
            }
        });
    }
}

template<class T, class ...Args>
auto Threadpool::enque(T&& f, Args&& ...args) -> std::future<typename std::result_of<T(Args...)>::type> {
    using type_name = typename std::result_of<T(Args...)>::type;
    auto task = std::make_shared<std::packaged_task<type_name()>>(
        std::bind(std::forward<T>(f), std::forward<Args>(args)...));
    
    std::future<type_name> res = task->get_future();
    {
        std::unique_lock<std::mutex> lock(mux);
        if (stop) throw std::runtime_error("enqueue on stopped ThreadPool");
        tasks.emplace([task] { (*task)(); });
    }
    condition.notify_one();
    return res;
}

Threadpool::~Threadpool() {
    {
        std::unique_lock<std::mutex> lock(mux);
        stop = true;
    }
    condition.notify_all();
    for (std::thread& work : worker)
        work.join();
}

// ==========================================
// 2. 物理场 HeatGrid (使用一维数组 + 指针优化)
// ==========================================
class HeatGrid {
    int size;
    std::unique_ptr<double[]> data;
public:
    HeatGrid(int N) : size(N) {
        data = std::make_unique<double[]>(N * N);
        std::fill(data.get(), data.get() + N * N, 0.0);

    //    #paramel omp parallel for schedule(static)
    //    for(int i =0 ;i<N*N ;i++)
    //    {
    //     data[i]=0.0

    //    }
    }
    // 获取行指针，用于指针提升优化
    inline double* row(int y) { return &data[y * size]; }
    inline const double* row(int y) const { return &data[y * size]; }
    
    inline double at(int x, int y) const { return data[y * size + x]; }
    inline double& at(int x, int y) { return data[y * size + x]; }
    int getSize() const { return size; }
};

// 纯计算函数：不涉及线程管理，只管算一块区域
void update_block_task(const HeatGrid* old_g, HeatGrid* new_g, int start_y, int end_y) {
    int N = old_g->getSize();
    // 指针提升 (Pointer Hoisting) - 极致性能的核心
    for (int y = start_y; y < end_y; ++y) {
        const double* r_up   = old_g->row(y - 1);
        const double* r_curr = old_g->row(y);
        const double* r_down = old_g->row(y + 1);
        double* r_new        = new_g->row(y);

        for (int x = 1; x < N - 1; ++x) {
            r_new[x] = 0.25 * (r_up[x] + r_down[x] + r_curr[x-1] + r_curr[x+1]);
        }
    }
}

// ==========================================
// 3. Main：用线程池编排任务
// ==========================================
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
    
    // 初始化
    HeatGrid grid_a(N); grid_a.at(N/2, N/2) = 1000.0;
    HeatGrid grid_b(N);

    // 1. 初始化你的线程池
    int n_threads = std::thread::hardware_concurrency();
    if (n_threads == 0) n_threads = 4;
    Threadpool pool(n_threads); 

    std::cout << "V5:Using User's ThreadPool with " << n_threads << " threads." << std::endl;
  //  std::cout << "Grid: " << N << "x" << N << std::endl;

    auto start = std::chrono::high_resolution_clock::now();

    // 用于实现 Barrier 的 Future 列表
    std::vector<std::future<void>> futures;
    futures.reserve(n_threads); // 预分配内存，避免 vector 扩容开销

    int chunk_size = N / n_threads;

    for (int i = 0; i < STEPS; ++i) {
        HeatGrid* src = (i % 2 == 0) ? &grid_a : &grid_b;
        HeatGrid* dst = (i % 2 == 0) ? &grid_b : &grid_a;

        futures.clear(); // 清空上一轮的凭证

        // --- 分发任务 (Scatter) ---
        for (int t = 0; t < n_threads; ++t) {
            int start_y = (t == 0) ? 1 : t * chunk_size;
            int end_y = (t == n_threads - 1) ? N - 1 : (t + 1) * chunk_size;

            // 把任务丢进你的线程池
            // 注意：这里传指针 &grid，不要传对象拷贝
            futures.emplace_back(
                pool.enque(update_block_task, src, dst, start_y, end_y)
            );
        }

        // --- 同步屏障 (Barrier) ---
        // 主线程在这里等待，直到池子里所有任务都做完
        for (auto& f : futures) {
            f.get(); // 阻塞等待
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;
    
    // 验证
    double center_temp = (STEPS % 2 == 0) ? grid_a.at(N/2, N/2) : grid_b.at(N/2, N/2);

    std::cout << "Time: " << diff.count() << " s" << std::endl;
    std::cout << "Center Temp: " << center_temp << " (Check)" << std::endl;

    return 0;
}