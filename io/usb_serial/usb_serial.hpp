#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

#include <Eigen/Dense>
#include "serial/serial.h"

namespace io
{

typedef union {
  uint8_t i8[4];
  float f32;
  int32_t i32;
} F32ToI32;

struct Dataframe {
  // 程序内部和串口线上均使用弧度。
  // 对外数据已经过 yaw_sign/pitch_sign 修正，处于上位机逻辑坐标系。
  float yaw = 0;
  float pitch = 0;
};

struct ImuStamped {
  Eigen::Quaterniond q;
  std::chrono::steady_clock::time_point timestamp;
};

class UsbSerial
{
public:
  explicit UsbSerial(const std::string & config_path);
  ~UsbSerial();

  Eigen::Quaterniond imu_at(std::chrono::steady_clock::time_point timestamp);
  void send(const Dataframe & tx_data);
  Dataframe latest_rx() const;

  struct Stats {
    uint64_t rx_frames = 0;
    uint64_t sync_fails = 0;
    uint64_t flag_fails = 0;
    uint64_t stale_warnings = 0;
  };
  Stats stats() const;

  double bullet_speed = 15.0;
  double yaw_sign = 1.0;
  double pitch_sign = 1.0;
  double stale_threshold_ms = 500.0;
  int send_interval_ms = 20;  // 发送间隔ms，0=不限速。下位机接收上限约24Hz

private:
  void init_serial(const std::string & port, int baudrate);
  void comm_thread_func();
  void serial_write(const Dataframe & tx);
  bool serial_read(Dataframe & rx);

  serial::Serial serial_;
  std::thread comm_thread_;
  std::atomic<bool> stop_thread_{false};

  std::mutex tx_mutex_;
  Dataframe latest_tx_data_;
  std::chrono::steady_clock::time_point tx_update_time_;

  mutable std::mutex imu_mutex_;
  std::deque<ImuStamped> imu_buf_;
  static constexpr size_t IMU_BUF_MAX = 200;

  mutable std::mutex rx_mutex_;
  Dataframe latest_rx_data_;

  // 通信统计
  std::atomic<uint64_t> rx_frames_{0};
  std::atomic<uint64_t> sync_fails_{0};
  std::atomic<uint64_t> flag_fails_{0};
  mutable std::atomic<uint64_t> stale_warnings_{0};

  // 最后收到/发出有效帧的时间
  std::chrono::steady_clock::time_point last_rx_time_;
  std::chrono::steady_clock::time_point last_send_time_;
};

}  // namespace io
