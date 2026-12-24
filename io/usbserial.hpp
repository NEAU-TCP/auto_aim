#ifndef IO__USBSERIAL_HPP
#define IO__USBSERIAL_HPP

#include <Eigen/Geometry>
#include <chrono>
#include <string>
#include <thread>
#include "io/command.hpp"
#include "io/cboard.hpp"
#include "serial/serial.h"
#include "tools/logger.hpp"
#include "tools/thread_safe_queue.hpp"
#include "tools/yaml.hpp"

namespace io
{

class USBSerial
{
public:
  double bullet_speed = 15.0;
  Mode mode = Mode::auto_aim;
  ShootMode shoot_mode = ShootMode::left_shoot;
  double ft_angle = 0;

  USBSerial(const std::string & config_path);
  ~USBSerial();

  Eigen::Quaterniond imu_at(std::chrono::steady_clock::time_point timestamp);
  void send(Command command);

private:
  typedef union {
    uint8_t i8[4];
    float f32;
    int32_t i32;
  } F32ToI32;

  struct IMUData {
    Eigen::Quaterniond q;
    std::chrono::steady_clock::time_point timestamp;
  };

  serial::Serial ser_;
  tools::ThreadSafeQueue<IMUData> queue_;
  IMUData data_ahead_;
  IMUData data_behind_;
  bool running_ = true;

  void recv_loop();
};

}  // namespace io
#endif
