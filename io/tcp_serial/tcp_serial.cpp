#include "tcp_serial.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace io
{
namespace
{
constexpr size_t RX_SIZE = 46;
constexpr size_t TX_SIZE = 28;
constexpr uint8_t RX_HEAD = 0x5A;
constexpr uint8_t TX_TYPE = 0xA0;
constexpr float YAW_FEEDBACK_SCALE = 57.3F;
constexpr std::array<uint8_t, 4> RX_TAIL{0xF5, 0x00, 0xAA, 0x0A};
constexpr uint8_t TX_TAIL = 0x0A;
float read_f32(const uint8_t * data)
{
  float value = 0.0F;
  std::memcpy(&value, data, sizeof(value));
  return value;
}

void write_f32(uint8_t * data, float value)
{
  std::memcpy(data, &value, sizeof(value));
}

bool finite_state(const NavState & state)
{
  return state.q.coeffs().allFinite() && std::isfinite(state.yaw_vel) && std::isfinite(state.yaw) &&
         std::isfinite(state.pitch_vel) && std::isfinite(state.pitch) &&
         std::isfinite(state.bullet_speed);
}
}  // namespace

TcpSerial::TcpSerial(const std::string & config_path)
{
  const auto yaml = YAML::LoadFile(config_path);
  const std::string port = yaml["tcp_serial_port"] ? yaml["tcp_serial_port"].as<std::string>()
                                                    : "/dev/ttyACM0";
  const int baudrate = yaml["tcp_serial_baudrate"] ? yaml["tcp_serial_baudrate"].as<int>() : 921600;
  send_rate_hz_ = yaml["tcp_serial_send_rate_hz"]
                    ? yaml["tcp_serial_send_rate_hz"].as<double>()
                    : 0.0;
  pitch_zero_offset_ = yaml["pitch_zero_offset"]
                         ? yaml["pitch_zero_offset"].as<double>() / 57.3
                         : 0.0;
  pitch_sign_ = yaml["tcp_serial_pitch_sign"]
                  ? yaml["tcp_serial_pitch_sign"].as<double>()
                  : 1.0;
  if (send_rate_hz_ < 0.0) {
    throw std::runtime_error("tcp_serial_send_rate_hz must be >= 0");
  }
  try {
    serial_.setPort(port);
    serial_.setBaudrate(static_cast<uint32_t>(baudrate));
    serial_.setFlowcontrol(serial::flowcontrol_none);
    serial_.setParity(serial::parity_none);
    serial_.setStopbits(serial::stopbits_one);
    serial_.setBytesize(serial::eightbits);
    auto timeout = serial::Timeout::simpleTimeout(5);
    serial_.setTimeout(timeout);
    serial_.open();
  } catch (const std::exception & error) {
    throw std::runtime_error("failed to open " + port + ": " + error.what());
  }

  // RX/TX communication must run independently of the camera loop. Keep the
  // per-frame RX log disabled, but do start the protocol worker thread.
  // tools::logger()->info("[TcpSerial] initialized on {} @ {}", port, baudrate);
  thread_ = std::thread(&TcpSerial::comm_thread_func, this);
}

TcpSerial::~TcpSerial()
{
  stop_ = true;
  if (thread_.joinable()) thread_.join();
  if (serial_.isOpen()) serial_.close();
}

void TcpSerial::send(const GimbalCommand & command)
{
  std::lock_guard<std::mutex> lock(tx_mutex_);
  latest_command_ = command;
  command_generation_.fetch_add(1, std::memory_order_release);
  command_ready_ = true;
}

NavState TcpSerial::latest_state() const
{
  std::lock_guard<std::mutex> lock(state_mutex_);
  return latest_state_;
}

bool TcpSerial::connected() const
{
  return connected_.load();
}

void TcpSerial::write_command(const GimbalCommand & command)
{
  std::array<uint8_t, TX_SIZE> frame{};
  frame[0] = RX_HEAD;
  frame[1] = TX_TYPE;
  // A0 carries the MPC position, velocity, and acceleration command.
  write_f32(frame.data() + 2, command.yaw_acc);
  write_f32(frame.data() + 6, command.yaw_vel);
  write_f32(frame.data() + 10, command.yaw);
  write_f32(frame.data() + 14, command.pitch_acc);
  write_f32(frame.data() + 18, command.pitch_vel);
  write_f32(frame.data() + 22, command.pitch);
  frame[26] = command.gimbal_control;
  frame[27] = TX_TAIL;
  serial_.write(frame.data(), frame.size());
}

bool TcpSerial::read_state(NavState & state)
{
  std::array<uint8_t, RX_SIZE> frame{};
  size_t used = 0;
  while (used < RX_SIZE) {
    uint8_t byte = 0;
    if (serial_.read(&byte, 1) != 1) return false;
    if (used == 0 && byte != RX_HEAD) continue;
    frame[used++] = byte;
  }

  if (!std::equal(RX_TAIL.begin(), RX_TAIL.end(), frame.begin() + 42)) return false;
  const float q0 = read_f32(frame.data() + 1);
  const float q1 = read_f32(frame.data() + 5);
  const float q2 = read_f32(frame.data() + 9);
  const float q3 = read_f32(frame.data() + 13);
  state.q = Eigen::Quaterniond(q0, q1, q2, q3);
  state.q.normalize();
  // The lower controller returns yaw and yaw rate divided by 57.3.
  state.yaw_vel = read_f32(frame.data() + 17) * YAW_FEEDBACK_SCALE;
  state.yaw = read_f32(frame.data() + 21) * YAW_FEEDBACK_SCALE;
  state.pitch_vel = read_f32(frame.data() + 25);
  state.pitch = read_f32(frame.data() + 29);
  state.bullet_speed = read_f32(frame.data() + 33);
  uint32_t tick = 0;
  std::memcpy(&tick, frame.data() + 37, sizeof(tick));
  state.time_ms = tick;
  state.mode = frame[41];
  state.received_at = std::chrono::steady_clock::now();
  return finite_state(state);
}

void TcpSerial::comm_thread_func()
{
  const auto fixed_period = send_rate_hz_ > 0.0
                              ? std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                  std::chrono::duration<double>(1.0 / send_rate_hz_))
                              : std::chrono::steady_clock::duration::zero();
  auto last_send = std::chrono::steady_clock::now() - fixed_period;
  // auto last_rx_log = std::chrono::steady_clock::now() - std::chrono::milliseconds(100);
  while (!stop_) {
    try {
      NavState state;
      if (read_state(state)) {
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          latest_state_ = state;
          state_buffer_.push_back(state);
          while (state_buffer_.size() > STATE_BUFFER_SIZE) state_buffer_.pop_front();
        }

        // const auto rx_now = std::chrono::steady_clock::now();
        // if (rx_now - last_rx_log >= std::chrono::milliseconds(100)) {
        //   tools::logger()->info(
        //     "[RX] yaw={:.6f}rad ({:.2f}deg) pitch={:.6f}rad ({:.2f}deg) "
        //     "yaw_vel={:.6f}rad/s pitch_vel={:.6f}rad/s bullet={:.2f}m/s "
        //     "time_ms={} mode={} q=[{:.6f} {:.6f} {:.6f} {:.6f}]",
        //     state.yaw, state.yaw * 57.2957795, state.pitch, state.pitch * 57.2957795,
        //     state.yaw_vel, state.pitch_vel, state.bullet_speed, state.time_ms, state.mode,
        //     state.q.w(), state.q.x(), state.q.y(), state.q.z());
        //   last_rx_log = rx_now;
        // }

        state_valid_ = true;
        connected_ = true;
      }

      // Feedback alone must not trigger an absolute-angle command. The first
      // A0 frame is sent only after the main loop submits a real command.
      if (!state_valid_.load() || !command_ready_.load()) continue;

      const auto now = std::chrono::steady_clock::now();
      uint64_t generation = 0;
      if (send_rate_hz_ > 0.0 && now - last_send < fixed_period) continue;

      GimbalCommand command;
      {
        std::lock_guard<std::mutex> lock(tx_mutex_);
        command = latest_command_;
        generation = command_generation_.load(std::memory_order_acquire);
      }
      if (send_rate_hz_ <= 0.0 && generation == sent_command_generation_) continue;

      write_command(command);
      sent_command_generation_ = generation;
      last_send = now;
    } catch (const std::exception & error) {
      connected_ = false;
      state_valid_ = false;
      command_ready_ = false;
      tools::logger()->error("[TcpSerial] communication error: {}", error.what());
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  }
}

Eigen::Quaterniond TcpSerial::imu_at(std::chrono::steady_clock::time_point timestamp)
{
  std::lock_guard<std::mutex> lock(state_mutex_);
  if (state_buffer_.empty()) return Eigen::Quaterniond::Identity();
  Eigen::Quaterniond q;
  double pitch = 0.0;
  if (timestamp <= state_buffer_.front().received_at) {
    q = state_buffer_.front().q;
    pitch = state_buffer_.front().pitch;
  } else if (timestamp >= state_buffer_.back().received_at) {
    q = state_buffer_.back().q;
    pitch = state_buffer_.back().pitch;
  } else {
    for (size_t i = 1; i < state_buffer_.size(); ++i) {
      if (timestamp <= state_buffer_[i].received_at) {
        const auto & a = state_buffer_[i - 1];
        const auto & b = state_buffer_[i];
        const double dt = std::chrono::duration<double>(b.received_at - a.received_at).count();
        const double k = dt > 1e-9
                           ? std::chrono::duration<double>(timestamp - a.received_at).count() / dt
                           : 0.0;
        q = a.q.slerp(k, b.q).normalized();
        pitch = a.pitch + k * (b.pitch - a.pitch);
        break;
      }
    }
  }

  // Keep IMU yaw and roll, replacing only ZYX pitch with the calibrated motor
  // feedback. pitch_zero_offset is specified in degrees in the RX convention.
  Eigen::Vector3d ypr = tools::eulers(q, 2, 1, 0);
  ypr[1] = pitch_sign_ * (pitch - pitch_zero_offset_);
  return Eigen::Quaterniond(tools::rotation_matrix(ypr)).normalized();
}
}  // namespace io
