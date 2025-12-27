#include <gtest/gtest.h>
#include "../src/fdtd2d_test.h"
#include <cmath>

// 测试套件类（可选，也可以直接用 TEST）
class FDTDTest : public ::testing::Test {
protected:
    void SetUp() override {
        // 每个测试开始前执行
    }
};

// --- 1. 索引与边界测试 ---
TEST_F(FDTDTest, IndexMappingLogic) {
    int W = 10, H = 10;
    FDTD_2d_tmz sim(W, H, 0.01);

    // 测试正常索引
    EXPECT_EQ(sim.idx(0, 0), 0);          // 原点
    EXPECT_EQ(sim.idx(9, 0), 9);          // 第一行最后一个
    EXPECT_EQ(sim.idx(0, 1), 10);         // 第二行第一个 (因为是 j*Nx + i)
    EXPECT_EQ(sim.idx(5, 5), 55);         // 中间点

    // 测试越界异常
    EXPECT_THROW(sim.idx(-1, 0), std::out_of_range); // 左越界
    EXPECT_THROW(sim.idx(0, -1), std::out_of_range); // 下越界
    EXPECT_THROW(sim.idx(10, 0), std::out_of_range); // 右越界 (Nx=10, 最大idx是9)
    EXPECT_THROW(sim.idx(0, 10), std::out_of_range); // 上越界
}

// --- 2. 物理系数初始化测试 ---
TEST_F(FDTDTest, PhysicsCoefficients) {
    double res = 1e-3;
    FDTD_2d_tmz sim(100, 100, res);

    // 手算预期值
    double c0 = 299792458.0;
    double expected_dt = res / (c0 * std::sqrt(2.0)) * 0.99;
    
    // 验证 dt (允许极小误差)
    EXPECT_NEAR(sim.dt, expected_dt, 1e-15);
    
    // 验证 Ch 和 Ce 是否计算并大于 0
    EXPECT_GT(sim.Ch, 0.0);
    EXPECT_GT(sim.Ce, 0.0);
}

// --- 3. 对称性传播测试 (核心算法验证) ---
TEST_F(FDTDTest, PropagationSymmetry) {
    // 创建一个奇数大小的网格，保证有完美的中心点
    int N = 51;
    FDTD_2d_tmz sim(N, N, 1e-3);
    
    int center = N / 2; // 25
    
    // 在中心放置一个脉冲源
    sim.set_source(center, center, 1.0);
    
    // 运行几个时间步，让波传出去
    for(int t = 0; t < 10; ++t) {
        sim.update();
    }
    
    // 获取中心点四周的值
    double val_left  = sim.get_ez(center - 5, center);
    double val_right = sim.get_ez(center + 5, center);
    double val_down  = sim.get_ez(center, center - 5);
    double val_up    = sim.get_ez(center, center + 5);
    
    // 验证 1: 波传播到了这些点 (不为0)
    EXPECT_NE(val_left, 0.0);
    
    // 验证 2: 左右对称 (Abs误差 < 1e-10)
    EXPECT_NEAR(val_left, val_right, 1e-10) 
        << "Error: Left/Right asymmetry detected!";
        
    // 验证 3: 上下对称
    EXPECT_NEAR(val_up, val_down, 1e-10) 
        << "Error: Up/Down asymmetry detected!";
        
    // 验证 4: 对角线对称 (验证 dx=dy 是否正确处理)
    double val_top_right = sim.get_ez(center + 5, center + 5);
    double val_bot_left  = sim.get_ez(center - 5, center - 5);
    EXPECT_NEAR(val_top_right, val_bot_left, 1e-10);
}