/**
 * @file yaw_serial_test.cpp
 * @brief 每2s换向发送yaw角速度，电机来回摆动验证串口通信
 *
 * 用法:
 *   ./yaw_serial_test [端口] [yaw大小rad] [发送间隔ms] [换向周期s]
 *   默认: /dev/gimbal  0.3  1  2  (每2s换一次方向)
 *   Ctrl+C 退出
 */

#include <chrono>
#include <csignal>
#include <iostream>
#include <string>
#include <thread>
#include "serial/serial.h"

namespace {
volatile sig_atomic_t g_running = 1;
void sigint_handler(int) { g_running = 0; }
}

typedef union {
  uint8_t i8[4];
  float f32;
  int32_t i32;
} F32ToI32;

int main(int argc, char *argv[]) {
  signal(SIGINT, sigint_handler);
  signal(SIGTERM, sigint_handler);

  std::string port = "/dev/gimbal";
  double yaw_val = 0.3;
  int interval_ms = 1;
  double sweep_s = 2.0;

  if (argc > 1) port = argv[1];
  if (argc > 2) yaw_val = std::stod(argv[2]);
  if (argc > 3) interval_ms = std::stoi(argv[3]);
  if (argc > 4) sweep_s = std::stod(argv[4]);

  bool sweep_mode = (sweep_s > 0);

  std::cout << "========================================" << std::endl;
  std::cout << "  Yaw 串口测试 — Ctrl+C 退出" << std::endl;
  std::cout << "========================================" << std::endl;
  std::cout << "端口:     " << port << std::endl;
  std::cout << "yaw大小:  " << yaw_val << " rad  (" << yaw_val * 57.3f << " deg)" << std::endl;
  std::cout << "yaw速度:  ±" << yaw_val * 20.0f << std::endl;
  std::cout << "间隔:     " << interval_ms << " ms" << std::endl;
  std::cout << "换向周期: " << sweep_s << " s" << (sweep_mode ? " (来回摆动)" : " (关闭)") << std::endl;
  std::cout << "========================================" << std::endl;

  serial::Serial ser;
  ser.setPort(port);
  ser.setBaudrate(921600);
  auto to = serial::Timeout::simpleTimeout(5);
  ser.setTimeout(to);

  try {
    ser.open();
  } catch (const std::exception &e) {
    std::cerr << "[ERROR] 打开串口失败: " << e.what() << std::endl;
    return 1;
  }
  std::cout << "[INFO] 串口打开成功! 发送中..." << std::endl;

  uint8_t utx[22] = {0};
  utx[0] = 0xFA;
  utx[21] = (1 << 2);  // control=1, shoot=0

  F32ToI32 data[5];
  data[0].f32 = 0.0f;
  data[1].f32 = 0.0f;
  data[4].i32 = 0;

  unsigned long count = 0;
  int direction = 1;
  auto t_start = std::chrono::steady_clock::now();
  auto t_last_flip = t_start;

  while (g_running) {
    auto now = std::chrono::steady_clock::now();

    if (sweep_mode) {
      double since = std::chrono::duration<double>(now - t_last_flip).count();
      if (since >= sweep_s) {
        direction = -direction;
        t_last_flip = now;
        std::cout << "[FLIP] " << (direction > 0 ? ">>> 正转 >>>" : "<<< 反转 <<<")
                  << "  yaw=" << (direction * yaw_val) << " rad"
                  << "  速度=" << (direction * yaw_val * 20.0f) << std::endl;
      }
    }

    data[2].f32 = 10.0f;
    data[3].f32 = 10.0f;

    for (int i = 0; i < 5; i++)
      for (int j = 0; j < 4; j++)
        utx[i * 4 + j + 1] = data[i].i8[j];

    try {
      ser.write(utx, 22);
      count++;
    } catch (const std::exception &e) {
      std::cerr << "\n[ERROR] " << e.what() << std::endl;
      break;
    }

    if (count % 500 == 0) {
      double t = std::chrono::duration<double>(now - t_start).count();
      std::cout << "[SEND] " << count << " 包, " << (count / t) << " Hz,  "
                << (direction > 0 ? "正转" : "反转") << std::endl;
    }

    if (interval_ms > 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
  }

  std::cout << "\n[INFO] 停止..." << std::endl;
  uint8_t stop[22] = {0};
  stop[0] = 0xFA;
  stop[21] = (1 << 2);
  for (int i = 0; i < 20; i++) {
    try { ser.write(stop, 22); } catch (...) { break; }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }

  ser.close();
  std::cout << "[INFO] 完成. 共 " << count << " 包" << std::endl;
  return 0;
}
