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

#define N_size 9999
#define Step_size 500
//单cpu 没有提升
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


class HeatGrid {
    int size;
    // 修改：使用裸指针，为了避免 make_unique 的默认初始化问题
    // 这样才能保证 First Touch 真正由子线程触发
    double* data; 

public:
    HeatGrid(int N) : size(N) {
        // new double[] 不会初始化内存（即内存是脏的），
        // 只有当我们写入时，OS 才会分配物理页
        data = new double[(size_t)N * N];
    }

    ~HeatGrid() {
        delete[] data;
    }

    // 修改：传指针，不要传 unique_ptr (无法拷贝)
    static void init_block_task(HeatGrid* g, int start_i, int end_i) {
        double* ptr = g->data; 
        for (int i = start_i; i < end_i; ++i) {
            ptr[i] = 0.0; // 【关键】在这里触发 First Touch，绑定物理内存到当前线程核心
        }
    }

    inline double* row(int y) { return &data[y * size]; }
    inline const double* row(int y) const { return &data[y * size]; }
    
    inline double at(int x, int y) const { return data[y * size + x]; }
    inline double& at(int x, int y) { return data[y * size + x]; }
    int getSize() const { return size; }
};

// 纯计算函数
void update_block_task(const HeatGrid* old_g, HeatGrid* new_g, int start_y, int end_y) {
    int N = old_g->getSize();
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


int main() {
    const int N = N_size;
    const int STEPS = Step_size;
    
    // 1. 初始化线程池
    unsigned int n_threads = std::thread::hardware_concurrency();
    if (n_threads == 0) n_threads = 4;
    Threadpool pool(n_threads); 

    std::cout << "Using User's ThreadPool (Full Customization) with " << n_threads << " threads." << std::endl;
    std::cout << "Grid: " << N << "x" << N << std::endl;

    auto start = std::chrono::high_resolution_clock::now();

    // 2. 创建对象 (此时并未分配物理内存)
    HeatGrid grid_a(N); 
    HeatGrid grid_b(N);

    // 3. 【并行初始化】(手动 First Touch)
    std::vector<std::future<void>> init_futures;
    long long total_elements = (long long)N * N;
    long long chunk_elem = total_elements / n_threads;

    for (int t = 0; t < n_threads; ++t) {
        int start = t * chunk_elem;
        // 处理余数，保证最后一个线程覆盖到底
        int end = (t == n_threads - 1) ? total_elements : (t + 1) * chunk_elem;
        
        // 这里的关键：哪个线程负责 init，以后就尽量让哪个线程负责 update
        // grid_a 和 grid_b 都需要并行初始化
        init_futures.emplace_back(pool.enque(HeatGrid::init_block_task, &grid_a, start, end));
        init_futures.emplace_back(pool.enque(HeatGrid::init_block_task, &grid_b, start, end));
    }
    
    // 等待初始化完成
    for (auto& f : init_futures) f.get();

    // 4. 【修正逻辑】必须在初始化全零之后，再设置热源！
    grid_a.at(N/2, N/2) = 1000.0;

    // 5. 开始计算循环
    std::vector<std::future<void>> futures;
    futures.reserve(n_threads);
    int chunk_size = N / n_threads; // 行分块

    for (int i = 0; i < STEPS; ++i) {
        HeatGrid* src = (i % 2 == 0) ? &grid_a : &grid_b;
        HeatGrid* dst = (i % 2 == 0) ? &grid_b : &grid_a;

        futures.clear();

        for (int t = 0; t < n_threads; ++t) {
            int start_y = (t == 0) ? 1 : t * chunk_size;
            int end_y = (t == n_threads - 1) ? N - 1 : (t + 1) * chunk_size;

            futures.emplace_back(
                pool.enque(update_block_task, src, dst, start_y, end_y)
            );
        }

        // Barrier
        for (auto& f : futures) {
            f.get();
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;
    
    double center_temp = (STEPS % 2 == 0) ? grid_a.at(N/2, N/2) : grid_b.at(N/2, N/2);

    std::cout << "Time: " << diff.count() << " s" << std::endl;
    std::cout << "Center Temp: " << center_temp << " (Check)" << std::endl;

    return 0;
}