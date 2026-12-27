#include <serial/serial.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

#include "tools/plotter.hpp"

namespace
{
constexpr size_t RX_SIZE = 46;
constexpr size_t TX_SIZE = 28;
constexpr size_t GAIN_TX_SIZE = 19;
constexpr float YAW_FEEDBACK_SCALE = 57.3F;

float get_f32(const uint8_t * data)
{
  float value = 0.0F;
  std::memcpy(&value, data, sizeof(value));
  return value;
}

void put_f32(uint8_t * data, float value)
{
  std::memcpy(data, &value, sizeof(value));
}

bool read_feedback(serial::Serial & serial_port, std::array<uint8_t, RX_SIZE> & frame)
{
  size_t used = 0;
  while (used < RX_SIZE) {
    uint8_t byte = 0;
    if (serial_port.read(&byte, 1) != 1) return false;
    if (used == 0 && byte != 0x5A) continue;
    frame[used++] = byte;
  }
  return frame[42] == 0xF5 && frame[43] == 0x00 && frame[44] == 0xAA && frame[45] == 0x0A;
}

std::array<uint8_t, TX_SIZE> make_command(float yaw, float pitch)
{
  std::array<uint8_t, TX_SIZE> frame{};
  frame[0] = 0x5A;
  frame[1] = 0xA0;
  put_f32(frame.data() + 2, 0.0F);   // Acc_Yaw, rad/s^2
  put_f32(frame.data() + 6, 0.0F);   // Vel_Yaw, rad/s
  put_f32(frame.data() + 10, yaw);   // Ang_Yaw, rad
  put_f32(frame.data() + 14, 0.0F);  // Acc_Pitch, rad/s^2
  put_f32(frame.data() + 18, 0.0F);  // Vel_Pitch, rad/s
  put_f32(frame.data() + 22, pitch); // Ang_Pitch, rad
  frame[26] = 0x80;                  // GimbalControl: enable upper control, shoot=0
  frame[27] = 0x0A;
  return frame;
}

std::array<uint8_t, GAIN_TX_SIZE> make_feedforward()
{
  std::array<uint8_t, GAIN_TX_SIZE> frame{};
  frame[0] = 0x5A;
  frame[1] = 0xA1;
  // Keep all feed-forward gains at zero for a pure position response test.
  frame[18] = 0x0A;
  return frame;
}

void print_feedback(const std::array<uint8_t, RX_SIZE> & feedback, uint64_t index, float target_yaw,
                    float target_pitch)
{
  const float yaw_vel = get_f32(feedback.data() + 17) * YAW_FEEDBACK_SCALE;
  const float yaw = get_f32(feedback.data() + 21) * YAW_FEEDBACK_SCALE;
  const float pitch_vel = get_f32(feedback.data() + 25);
  const float pitch = get_f32(feedback.data() + 29);
  const float bullet_speed = get_f32(feedback.data() + 33);
  std::cout << "valid=" << index << " yaw=" << yaw << " rad err=" << target_yaw - yaw
            << " rad yaw_vel=" << yaw_vel << " rad/s pitch=" << pitch
            << " rad err=" << target_pitch - pitch << " rad pitch_vel=" << pitch_vel
            << " rad/s bullet=" << bullet_speed << " m/s mode="
            << static_cast<unsigned>(feedback[41]) << '\n';
}
}  // namespace

int main(int argc, char ** argv)
{
  const std::string port = argc > 1 ? argv[1] : "/dev/ttyACM0";
  const bool has_target_yaw = argc > 2;
  const bool has_target_pitch = argc > 3;
  float target_yaw = has_target_yaw ? std::stof(argv[2]) : 0.0F;
  float target_pitch = has_target_pitch ? std::stof(argv[3]) : 0.0F;
  const double seconds = argc > 4 ? std::stod(argv[4]) : 10.0;
  const double hz = argc > 5 ? std::stod(argv[5]) : 50.0;

  if (hz <= 0.0) {
    std::cerr << "nav_gimbal_response_test: send frequency must be positive\n";
    return 1;
  }

  try {
    tools::Plotter plotter;
    serial::Serial serial_port;
    serial_port.setPort(port);
    serial_port.setBaudrate(921600);
    auto timeout = serial::Timeout::simpleTimeout(5);
    serial_port.setTimeout(timeout);
    serial_port.setBytesize(serial::eightbits);
    serial_port.setParity(serial::parity_none);
    serial_port.setStopbits(serial::stopbits_one);
    serial_port.setFlowcontrol(serial::flowcontrol_none);
    serial_port.open();
    serial_port.flushInput();

    // Read feedback before the first command. With no explicit target, hold the
    // current pose instead of implicitly commanding the protocol zero position.
    std::array<uint8_t, RX_SIZE> initial_feedback{};
    const auto feedback_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!read_feedback(serial_port, initial_feedback)) {
      if (std::chrono::steady_clock::now() >= feedback_deadline) {
        throw std::runtime_error("did not receive a valid initial feedback frame");
      }
    }
    if (!has_target_yaw) target_yaw = get_f32(initial_feedback.data() + 21);
    if (!has_target_pitch) target_pitch = get_f32(initial_feedback.data() + 29);

    const auto command = make_command(target_yaw, target_pitch);
    const auto feedforward = make_feedforward();
    std::cout << std::fixed << std::setprecision(6)
              << "port=" << port << " target_yaw=" << target_yaw << " rad target_pitch="
              << target_pitch << " rad hz=" << hz << "\n";

    uint64_t valid = 0;
    uint64_t invalid = 0;
    const auto start = std::chrono::steady_clock::now();
    auto next_send = start;
    while (seconds <= 0.0 || std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < seconds) {
      serial_port.write(command.data(), command.size());
      serial_port.write(feedforward.data(), feedforward.size());

      next_send += std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(1.0 / hz));
      std::this_thread::sleep_until(next_send);

      std::array<uint8_t, RX_SIZE> feedback{};
      if (!read_feedback(serial_port, feedback)) {
        ++invalid;
        continue;
      }

      ++valid;
      print_feedback(feedback, valid, target_yaw, target_pitch);

      const float rx_yaw = get_f32(feedback.data() + 21) * YAW_FEEDBACK_SCALE;
      const float rx_pitch = get_f32(feedback.data() + 29);
      const float rx_yaw_vel = get_f32(feedback.data() + 17) * YAW_FEEDBACK_SCALE;
      const float rx_pitch_vel = get_f32(feedback.data() + 25);
      nlohmann::json data;
      data["t"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      data["tx_yaw"] = target_yaw;
      data["tx_pitch"] = target_pitch;
      data["rx_yaw"] = rx_yaw;
      data["rx_pitch"] = rx_pitch;
      data["rx_yaw_vel"] = rx_yaw_vel;
      data["rx_pitch_vel"] = rx_pitch_vel;
      data["yaw_error"] = target_yaw - rx_yaw;
      data["pitch_error"] = target_pitch - rx_pitch;
      plotter.plot(data);
    }

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "valid=" << valid << " invalid=" << invalid << " rate="
              << valid / std::max(elapsed, 1e-6) << " Hz\n";
  } catch (const std::exception & error) {
    std::cerr << "nav_gimbal_response_test: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
