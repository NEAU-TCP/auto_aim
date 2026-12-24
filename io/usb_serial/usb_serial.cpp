#include "usb_serial.hpp"

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <iostream>

#include "tools/logger.hpp"

namespace io
{

UsbSerial::UsbSerial(const std::string & config_path)
{
  auto yaml = YAML::LoadFile(config_path);

  std::string port = yaml["usb_serial_port"] ? yaml["usb_serial_port"].as<std::string>() : "";
  int baudrate = yaml["usb_serial_baudrate"] ? yaml["usb_serial_baudrate"].as<int>() : 0;
  double bs = yaml["usb_serial_bullet_speed"] ? yaml["usb_serial_bullet_speed"].as<double>() : 0;

  if (port.empty()) {
    port = "/dev/ttyUSB0";
    tools::logger()->warn("[UsbSerial] usb_serial_port not set, default: {}", port);
  }
  if (baudrate <= 0) {
    baudrate = 921600;
    tools::logger()->warn("[UsbSerial] usb_serial_baudrate not set, default: {}", baudrate);
  }
  if (bs > 0) {
    bullet_speed = bs;
  } else {
    tools::logger()->warn("[UsbSerial] usb_serial_bullet_speed not set, default: {}", bullet_speed);
  }
  if (yaml["usb_serial_yaw_sign"]) {
    yaw_sign = yaml["usb_serial_yaw_sign"].as<double>();
  }
  if (yaml["usb_serial_pitch_sign"]) {
    pitch_sign = yaml["usb_serial_pitch_sign"].as<double>();
  }
  if (yaml["usb_serial_send_interval_ms"]) {
    send_interval_ms = yaml["usb_serial_send_interval_ms"].as<int>();
  }
  tools::logger()->info("[UsbSerial] yaw_sign={}, pitch_sign={}", yaw_sign, pitch_sign);

  init_serial(port, baudrate);
  comm_thread_ = std::thread(&UsbSerial::comm_thread_func, this);

  tools::logger()->info("[UsbSerial] initialized on {} @ {}", port, baudrate);
}

UsbSerial::~UsbSerial()
{
  stop_thread_ = true;
  if (comm_thread_.joinable()) {
    comm_thread_.join();
  }
  if (serial_.isOpen()) {
    serial_.close();
  }
}

void UsbSerial::init_serial(const std::string & port, int baudrate)
{
  try {
    serial_.setPort(port);
    serial_.setBaudrate(static_cast<uint32_t>(baudrate));
    serial_.setFlowcontrol(serial::flowcontrol_none);
    serial_.setParity(serial::parity_none);
    serial_.setStopbits(serial::stopbits_one);
    serial_.setBytesize(serial::eightbits);
    serial::Timeout time_out = serial::Timeout::simpleTimeout(5);
    serial_.setTimeout(time_out);
    serial_.open();
    usleep(1000000);

    tools::logger()->info("[UsbSerial] serial port {} opened", port);
  } catch (serial::IOException & e) {
    tools::logger()->error("[UsbSerial] failed to open {}: {}", port, e.what());
    exit(1);
  }
}

// ============================================================================
// 通信线程：发送指令 → 读取回传 → 解析 → 存入环形缓冲区
// ============================================================================
void UsbSerial::comm_thread_func()
{
  try {
    while (!stop_thread_) {
    if (!serial_.isOpen()) {
      tools::logger()->warn("[UsbSerial] serial port not open");
      usleep(100000);
      continue;
    }

    // 1. 构造并发送绝对目标角。上位机短暂卡住时保持上一目标角。
    Dataframe tx;
    {
      std::lock_guard<std::mutex> lk(tx_mutex_);
      tx = latest_tx_data_;
    }

    // 发送节流：send_interval_ms=0 不限速，>0 则保证最小间隔
    if (send_interval_ms > 0) {
      auto now = std::chrono::steady_clock::now();
      auto since_last = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_send_time_);
      if (since_last.count() < send_interval_ms) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
    }
      serial_write(tx);
      last_send_time_ = std::chrono::steady_clock::now();

      // 2. 读取回传（timeout 5ms，匹配云台响应速度）
      Dataframe rx;
      if (!serial_read(rx)) continue;

      auto now = std::chrono::steady_clock::now();
      last_rx_time_ = now;
      rx_frames_++;

      {
        std::lock_guard<std::mutex> lk(rx_mutex_);
        latest_rx_data_ = rx;
      }

      // yaw 电机在下(绕世界 Z)，pitch 电机在上(绕云台 Y)。
      // rx 已经是上位机逻辑坐标系角度，不能在这里重复应用方向修正。
      Eigen::Quaterniond q =
        Eigen::AngleAxisd(rx.yaw, Eigen::Vector3d::UnitZ()) *
        Eigen::AngleAxisd(rx.pitch, Eigen::Vector3d::UnitY());
      q.normalize();

      {
        std::lock_guard<std::mutex> lk(imu_mutex_);
        imu_buf_.push_back({q, now});
        while (imu_buf_.size() > IMU_BUF_MAX) {
          imu_buf_.pop_front();
        }
      }
    }

    // // 每秒输出一次统计（调试用，正式运行时注释掉）
    // auto now = std::chrono::steady_clock::now();
    // if (now - last_stats_time > std::chrono::seconds(1)) {
    //   auto s = stats();
    //   tools::logger()->info(
    //     "[UsbSerial] stats: rx={} sync_fail={} flag_fail={} stale={}",
    //     s.rx_frames, s.sync_fails, s.flag_fails, s.stale_warnings);
    //   last_stats_time = now;
    // }
  } catch (const std::exception & e) {
    tools::logger()->error("[UsbSerial] communication thread stopped: {}", e.what());
  } catch (...) {
    tools::logger()->error("[UsbSerial] communication thread stopped: unknown exception");
  }
}

// ============================================================================
// 编码并发送 10 字节帧：0x0A + yaw(float, rad) + pitch(float, rad) + 0xA5
// ============================================================================
void UsbSerial::serial_write(const Dataframe & tx)
{
  F32ToI32 yaw, pitch;
  // 线上使用弧度；从上位机逻辑坐标系转换到下位机电机坐标系。
  yaw.f32 = static_cast<float>(yaw_sign * tx.yaw);
  pitch.f32 = static_cast<float>(pitch_sign * tx.pitch);

  uint8_t buf[10] = {0};
  buf[0] = 0x0A;
  buf[9] = 0xA5;
  for (int j = 0; j < 4; j++) {
    buf[1 + j] = yaw.i8[j];
    buf[5 + j] = pitch.i8[j];
  }

  // 打印最终线上数值（弧度，已完成方向修正），便于与下位机解析结果逐帧对照。
  // tools::logger()->info(
  //   "[UsbSerial][TX] yaw={:.5f}rad pitch={:.5f}rad bytes={:02X} {:02X} {:02X} {:02X} "
  //   "{:02X} {:02X} {:02X} {:02X} {:02X} {:02X}",
  //   yaw.f32, pitch.f32,
  //   buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7], buf[8], buf[9]);

  serial_.write(buf, sizeof(buf));
}

// ============================================================================
// 帧头同步 + 定长读取：0x0A + yaw(float, rad) + pitch(float, rad) + 0xA5
// ============================================================================
bool UsbSerial::serial_read(Dataframe & rx)
{
  constexpr size_t FRAME_LEN = 10;
  constexpr int MAX_SYNC_BYTES = 64;

  // 1. 同步：找 0x0A 帧头
  uint8_t byte = 0;
  int scanned = 0;
  while (scanned < MAX_SYNC_BYTES) {
    size_t n = serial_.read(&byte, 1);
    if (n == 0) return false;
    scanned++;
    if (byte == 0x0A) break;
  }
  if (byte != 0x0A) {
    sync_fails_++;
    return false;
  }

  // 2. 读取剩余 9 字节
  uint8_t buf[FRAME_LEN];
  buf[0] = 0x0A;
  size_t got = serial_.read(buf + 1, FRAME_LEN - 1);
  if (got < FRAME_LEN - 1) {
    sync_fails_++;
    return false;
  }

  // 3. 校验帧尾。
  if (buf[9] != 0xA5) {
    flag_fails_++;
    return false;
  }

  // 4. 线上 yaw/pitch 均为弧度；转换到上位机逻辑坐标系。
  F32ToI32 yaw, pitch;
  for (int j = 0; j < 4; j++) {
    yaw.i8[j] = buf[1 + j];
    pitch.i8[j] = buf[5 + j];
  }
  rx.yaw = static_cast<float>(yaw_sign * yaw.f32);
  rx.pitch = static_cast<float>(pitch_sign * pitch.f32);

  return true;
}

// ============================================================================
// 非阻塞 imu_at：从环形缓冲区中插值或返回最新值
// ============================================================================
Eigen::Quaterniond UsbSerial::imu_at(std::chrono::steady_clock::time_point timestamp)
{
  std::lock_guard<std::mutex> lk(imu_mutex_);

  // 缓冲区为空：返回单位四元数
  if (imu_buf_.empty()) {
    auto age = std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - last_rx_time_)
                 .count();
    if (age > stale_threshold_ms) {
      stale_warnings_++;
      tools::logger()->warn(
        "[UsbSerial] IMU 数据过期 {:.0f}ms，请检查云台串口连接", age);
    }
    return Eigen::Quaterniond::Identity();
  }

  // 时间在缓冲区之前：返回最早的
  if (timestamp <= imu_buf_.front().timestamp) {
    return imu_buf_.front().q;
  }

  // 时间在缓冲区之后：返回最新的
  if (timestamp >= imu_buf_.back().timestamp) {
    return imu_buf_.back().q;
  }

  // 在缓冲区范围内：找前后两帧做 slerp 插值
  for (size_t i = 1; i < imu_buf_.size(); i++) {
    if (imu_buf_[i].timestamp >= timestamp) {
      auto & a = imu_buf_[i - 1];
      auto & b = imu_buf_[i];
      std::chrono::duration<double> t_ab = b.timestamp - a.timestamp;
      std::chrono::duration<double> t_ac = timestamp - a.timestamp;
      double k = (t_ab.count() > 1e-9) ? t_ac.count() / t_ab.count() : 0.0;
      return a.q.slerp(k, b.q).normalized();
    }
  }

  return imu_buf_.back().q;
}

// ============================================================================
UsbSerial::Stats UsbSerial::stats() const
{
  return {rx_frames_.load(), sync_fails_.load(), flag_fails_.load(), stale_warnings_.load()};
}

// ============================================================================
void UsbSerial::send(const Dataframe & tx_data)
{
  std::lock_guard<std::mutex> lk(tx_mutex_);
  latest_tx_data_ = tx_data;
  tx_update_time_ = std::chrono::steady_clock::now();
}

Dataframe UsbSerial::latest_rx() const
{
  std::lock_guard<std::mutex> lk(rx_mutex_);
  return latest_rx_data_;
}

}  // namespace io
