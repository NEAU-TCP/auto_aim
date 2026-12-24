#include <serial/serial.h>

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

namespace
{
constexpr size_t RX_SIZE = 46;
constexpr size_t TX_SIZE = 28;
constexpr size_t GAIN_TX_SIZE = 19;
constexpr float PI = 3.14159265358979323846F;
constexpr float TWO_PI = 2.0F * PI;
constexpr float YAW_FEEDBACK_SCALE = 57.3F;
constexpr std::array<uint8_t, 4> RX_TAIL{0xF5, 0x00, 0xAA, 0x0A};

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

float wrap_2pi(float angle)
{
  angle = std::fmod(angle, TWO_PI);
  return angle < 0.0F ? angle + TWO_PI : angle;
}

double unwrap_near(double value, double reference)
{
  while (value - reference > PI) value -= TWO_PI;
  while (value - reference < -PI) value += TWO_PI;
  return value;
}

struct Feedback
{
  float yaw = 0.0F;
  float pitch = 0.0F;
  float yaw_vel = 0.0F;
  float pitch_vel = 0.0F;
};

bool read_feedback(serial::Serial & serial_port, Feedback & feedback)
{
  std::array<uint8_t, RX_SIZE> frame{};
  size_t used = 0;
  while (used < RX_SIZE) {
    uint8_t byte = 0;
    if (serial_port.read(&byte, 1) != 1) return false;
    if (used == 0 && byte != 0x5A) continue;
    frame[used++] = byte;
  }
  if (frame[0] != 0x5A ||
      frame[42] != RX_TAIL[0] || frame[43] != RX_TAIL[1] ||
      frame[44] != RX_TAIL[2] || frame[45] != RX_TAIL[3]) return false;
  feedback.yaw_vel = read_f32(frame.data() + 17);
  feedback.yaw = read_f32(frame.data() + 21);
  feedback.yaw *= YAW_FEEDBACK_SCALE;
  feedback.pitch_vel = read_f32(frame.data() + 25);
  feedback.pitch = read_f32(frame.data() + 29);
  return std::isfinite(feedback.yaw) && std::isfinite(feedback.pitch) &&
         std::isfinite(feedback.yaw_vel) && std::isfinite(feedback.pitch_vel);
}

void send_command(serial::Serial & serial_port, float yaw, float pitch, uint8_t control)
{
  std::array<uint8_t, TX_SIZE> frame{};
  frame[0] = 0x5A;
  frame[1] = 0xA0;
  write_f32(frame.data() + 10, wrap_2pi(yaw));
  write_f32(frame.data() + 22, pitch);
  frame[26] = control;
  frame[27] = 0x0A;
  serial_port.write(frame.data(), frame.size());

  std::array<uint8_t, GAIN_TX_SIZE> feedforward{};
  feedforward[0] = 0x5A;
  feedforward[1] = 0xA1;
  feedforward[18] = 0x0A;
  serial_port.write(feedforward.data(), feedforward.size());
}

struct Average
{
  double yaw = 0.0;
  double pitch = 0.0;
  double yaw_vel = 0.0;
  double pitch_vel = 0.0;
};

Average collect(
  serial::Serial & serial_port, float yaw, float pitch, double settle_s, int samples,
  double yaw_reference)
{
  Average result;
  double yaw_sum = 0.0;
  double pitch_sum = 0.0;
  double yaw_vel_sum = 0.0;
  double pitch_vel_sum = 0.0;
  double first_yaw = 0.0;
  int valid = 0;
  const auto period = std::chrono::milliseconds(20);
  auto next_send = std::chrono::steady_clock::now();
  const auto settle_end = next_send + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                             std::chrono::duration<double>(settle_s));
  // The lower controller expects A0 to be refreshed continuously. Drain the
  // feedback stream while holding each test command before measuring it.
  while (std::chrono::steady_clock::now() < settle_end) {
    send_command(serial_port, yaw, pitch, 0x80);
    next_send += period;
    std::this_thread::sleep_until(next_send);
    Feedback feedback;
    read_feedback(serial_port, feedback);
  }

  while (valid < samples) {
    send_command(serial_port, yaw, pitch, 0x80);
    next_send += period;
    std::this_thread::sleep_until(next_send);
    Feedback feedback;
    if (!read_feedback(serial_port, feedback)) continue;
    if (valid == 0) first_yaw = feedback.yaw;
    yaw_sum += unwrap_near(feedback.yaw, first_yaw);
    pitch_sum += feedback.pitch;
    yaw_vel_sum += feedback.yaw_vel;
    pitch_vel_sum += feedback.pitch_vel;
    ++valid;
  }
  result.yaw = unwrap_near(yaw_sum / valid, yaw_reference);
  result.pitch = pitch_sum / valid;
  result.yaw_vel = yaw_vel_sum / valid;
  result.pitch_vel = pitch_vel_sum / valid;
  return result;
}

void usage(const char * program)
{
  std::cerr
    << "Usage: " << program << " PORT YAW_CENTER PITCH_CENTER [DELTA] [SETTLE_S] [SAMPLES]\n"
    << "  YAW_CENTER/PITCH_CENTER are raw A0 angles near the current pose.\n"
    << "  DELTA default 0.15 rad; SETTLE_S default 1.0; SAMPLES default 50.\n";
}
}  // namespace

int main(int argc, char ** argv)
try {
  if (argc < 4 || argc > 7) {
    usage(argv[0]);
    return 1;
  }
  const std::string port = argv[1];
  const float yaw_center = std::stof(argv[2]);
  const float pitch_center = std::stof(argv[3]);
  const float delta = argc > 4 ? std::stof(argv[4]) : 0.15F;
  const double settle_s = argc > 5 ? std::stod(argv[5]) : 1.0;
  const int samples = argc > 6 ? std::stoi(argv[6]) : 50;
  if (delta <= 0.0F || settle_s < 0.0 || samples < 3)
    throw std::runtime_error("delta must be positive, samples must be >= 3");

  serial::Serial serial_port(
    port, 921600, serial::Timeout::simpleTimeout(20), serial::eightbits,
    serial::parity_none, serial::stopbits_one, serial::flowcontrol_none);
  serial_port.flushInput();
  std::cout << std::fixed << std::setprecision(6)
            << "port=" << port << " yaw_center=" << yaw_center
            << " pitch_center=" << pitch_center << " delta=" << delta
            << " settle=" << settle_s << "s samples=" << samples << '\n'
            << "WARNING: raw A0 commands use GimbalControl=0x80. Keep clear.\n";

  const std::array<float, 3> yaw_targets{yaw_center - delta, yaw_center, yaw_center + delta};
  const std::array<float, 3> pitch_targets{pitch_center - delta, pitch_center, pitch_center + delta};
  std::array<Average, 3> yaw_points{};
  std::array<Average, 3> pitch_points{};
  auto measure = [&](float yaw, float pitch, Average & result, double yaw_reference) {
    result = collect(serial_port, yaw, pitch, settle_s, samples, yaw_reference);
    std::cout << "TX yaw=" << yaw << " pitch=" << pitch << " -> RX yaw=" << result.yaw
              << " pitch=" << result.pitch << " yaw_vel=" << result.yaw_vel
              << " pitch_vel=" << result.pitch_vel << '\n';
  };

  double yaw_reference = 0.0;
  measure(yaw_targets[0], pitch_center, yaw_points[0], yaw_reference);
  yaw_reference = yaw_points[0].yaw;
  measure(yaw_targets[1], pitch_center, yaw_points[1], yaw_reference);
  yaw_reference = yaw_points[1].yaw;
  measure(yaw_targets[2], pitch_center, yaw_points[2], yaw_reference);

  measure(yaw_center, pitch_targets[0], pitch_points[0], yaw_points[2].yaw);
  measure(yaw_center, pitch_targets[1], pitch_points[1], yaw_points[2].yaw);
  measure(yaw_center, pitch_targets[2], pitch_points[2], yaw_points[2].yaw);

  const double yaw_slope = (yaw_points[2].yaw - yaw_points[0].yaw) / (2.0 * delta);
  const double pitch_slope = (pitch_points[2].pitch - pitch_points[0].pitch) / (2.0 * delta);
  const double yaw_sign = yaw_slope >= 0.0 ? 1.0 : -1.0;
  const double pitch_sign = pitch_slope >= 0.0 ? 1.0 : -1.0;
  const double yaw_offset = yaw_points[1].yaw - yaw_sign * yaw_targets[1];
  const double pitch_offset = pitch_points[1].pitch - pitch_sign * pitch_targets[1];

  std::cout << "\nFitted raw relation (RX ~= sign * TX + offset):\n"
            << "  yaw:   sign=" << yaw_sign << " offset=" << wrap_2pi(yaw_offset) << " rad\n"
            << "  pitch: sign=" << pitch_sign << " offset=" << pitch_offset << " rad\n"
            << "Do not copy these values into serial_* until the physical convention is confirmed.\n";

  send_command(serial_port, yaw_center, pitch_center, 0x00);
  std::cout << "Returned to center and cleared GimbalControl.\n";
  return 0;
} catch (const std::exception & error) {
  std::cerr << "nav_protocol_calibrate: " << error.what() << '\n';
  return 1;
}
