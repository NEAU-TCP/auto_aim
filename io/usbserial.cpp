#include "usbserial.hpp"
#include "tools/math_tools.hpp"

namespace io
{

USBSerial::USBSerial(const std::string & config_path)
: queue_(5000)
{
  auto yaml = tools::load(config_path);
  auto port = tools::read<std::string>(yaml, "com_port");
  bullet_speed = 15.0;
  ser_.setPort(port);
  ser_.setBaudrate(921600);
  ser_.open();
  if (ser_.isOpen()) {
    tools::logger()->info("[USBSerial] Opened port: {}", port);
  } else {
    tools::logger()->error("[USBSerial] Failed to open port: {}", port);
    return;
  }
  auto now = std::chrono::steady_clock::now();
  Eigen::Quaterniond q_init = Eigen::Quaterniond::Identity();
  for (int i = 0; i < 10; i++) queue_.push({q_init, now});
  queue_.pop(data_ahead_);
  queue_.pop(data_behind_);
  tools::logger()->info("[USBSerial] Ready.");
}

USBSerial::~USBSerial()
{
  if (ser_.isOpen()) ser_.close();
}

void USBSerial::recv_loop() {}

Eigen::Quaterniond USBSerial::imu_at(std::chrono::steady_clock::time_point timestamp)
{
  return Eigen::Quaterniond::Identity();
}

void USBSerial::send(Command command)
{
  F32ToI32 data[5];
  data[0].f32 = 0.0f;
  data[1].f32 = 0.0f;

  if (command.control) {
    // yaw: 角度误差转速度，取反修正方向
    data[2].f32 = (float)(command.yaw * 20.0f);
    // pitch: 角度误差转位置增量，放大让响应更快
    data[3].f32 = (float)(command.pitch * 100.0f);
  } else {
    // 没有目标时发0，让遥控器接管
    data[2].f32 = 0.0f;
    data[3].f32 = 0.0f;
  }

  data[4].i32 = 0;

  uint8_t utx[22] = {0};
  utx[0] = 0xFA;
  utx[21] =
    ((command.shoot   ? 1 : 0) << 0) |
    ((command.control ? 1 : 0) << 2);

  for (int i = 0; i < 5; i++)
    for (int j = 0; j < 4; j++)
      utx[i * 4 + j + 1] = data[i].i8[j];

  try {
  tools::logger()->info("send: yaw={:.1f} pitch={:.1f} ctrl={} utx21={:02x}", 
  data[2].f32, data[3].f32, command.control, utx[21]);
    ser_.write(utx, 22);
    std::string urx = ser_.readline(30);
  } catch (const std::exception & e) {
    tools::logger()->warn("[USBSerial] error: {}", e.what());
  }
}

}  // namespace io
