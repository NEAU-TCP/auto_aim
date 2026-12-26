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

struct NavState
{
  Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
  float yaw_vel = 0.0F;
  float yaw = 0.0F;
  float pitch_vel = 0.0F;
  float pitch = 0.0F;
  float bullet_speed = 22.5F;
  uint32_t time_ms = 0;
  uint8_t mode = 0;
  std::chrono::steady_clock::time_point received_at{};
};

struct GimbalCommand
{
  float yaw_acc = 0.0F;
  float yaw_vel = 0.0F;
  float yaw = 0.0F;
  float pitch_acc = 0.0F;
  float pitch_vel = 0.0F;
  float pitch = 0.0F;
  // bit 0: shoot, bits 1-2: shoot speed (currently 0), bit 7: upper-control enable
  uint8_t gimbal_control = 0;
};

class TcpSerial
{
public:
  explicit TcpSerial(const std::string & config_path);
  ~TcpSerial();

  void send(const GimbalCommand & command);
  NavState latest_state() const;
  Eigen::Quaterniond imu_at(std::chrono::steady_clock::time_point timestamp);
  bool connected() const;

private:
  void comm_thread_func();
  bool read_state(NavState & state);
  void write_command(const GimbalCommand & command);

  serial::Serial serial_;
  std::thread thread_;
  std::atomic<bool> stop_{false};
  mutable std::mutex tx_mutex_;
  GimbalCommand latest_command_{};
  // A command is sent once for each update from the vision loop. The serial
  // worker still owns the port, so it consumes the latest command by sequence.
  std::atomic<uint64_t> command_generation_{0};
  uint64_t sent_command_generation_ = 0;
  double send_rate_hz_ = 0.0;
  double pitch_zero_offset_ = 0.0;
  double pitch_sign_ = 1.0;
  mutable std::mutex state_mutex_;
  NavState latest_state_{};
  std::deque<NavState> state_buffer_;
  static constexpr size_t STATE_BUFFER_SIZE = 200;
  // Feedback and command readiness are separate: receiving feedback alone must
  // not cause an absolute-angle command to be transmitted.
  std::atomic<bool> state_valid_{false};
  std::atomic<bool> command_ready_{false};
  std::atomic<bool> connected_{false};
};

}  // namespace io
