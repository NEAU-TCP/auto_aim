#include <serial/serial.h>

#include <yaml-cpp/yaml.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>

namespace
{
union FloatBytes
{
  float value;
  uint8_t bytes[4];
};

constexpr size_t FRAME_SIZE = 28;

// yaw 正弦参数：
//   在 1.4 ~ 2.2 rad 之间摆动（中心 1.8，幅度 0.4），正弦周期 0.3s（两相邻波谷间隔 0.3s）。
//   下发频率从 yaml 的 tcp_serial_send_rate_hz 读取（standard3.yaml 为 30 Hz），--hz 可覆盖。
constexpr double kPi = 3.14159265358979323846;
constexpr double kSinePeriodSec = 0.3;     // yaw 正弦周期 (s)
constexpr double kYawCenterRad = 1.8;      // yaw 正弦中心 (rad)
constexpr double kYawAmplitudeRad = 0.4;   // yaw 正弦幅度 (rad)

void put_float(uint8_t * frame, size_t offset, float value)
{
  FloatBytes data{value};
  std::memcpy(frame + offset, data.bytes, sizeof(data.bytes));
}

void print_usage(const char * program)
{
  std::cerr
    << "Usage: " << program << " [PORT] [options]\n"
    << "  --port PATH       serial port, default /dev/ttyACM0 (也可作为位置参数传入)\n"
    << "  --config PATH     yaml config, default configs/standard3.yaml\n"
    << "  --yaw RAD         yaw center, rad, default 1.8\n"
    << "  --pitch RAD       target pitch, rad, default 0\n"
    << "  --yaw-vel RAD_S   target yaw velocity, rad/s, default 0\n"
    << "  --yaw-acc RAD_S2  target yaw acceleration, rad/s^2, default 0\n"
    << "  --pitch-vel RAD_S target pitch velocity, rad/s, default 0\n"
    << "  --pitch-acc RAD_S2 target pitch acceleration, rad/s^2, default 0\n"
    << "  --shoot 0|1       shoot permission, default 0\n"
    << "  --hz HZ           override send frequency, default from config tcp_serial_send_rate_hz\n"
    << "  --seconds SEC     duration, 0 means until Ctrl-C\n";
}

template <typename T>
T parse(const char * value, const char * name)
{
  try {
    if constexpr (std::is_floating_point_v<T>) return static_cast<T>(std::stod(value));
    return static_cast<T>(std::stoll(value));
  } catch (...) {
    throw std::runtime_error(std::string("invalid value for ") + name + ": " + value);
  }
}

}  // namespace

int main(int argc, char ** argv)
{
  std::string port = "/dev/ttyACM0";
  std::string config_path = "configs/standard3.yaml";
  float yaw = static_cast<float>(kYawCenterRad);
  float pitch = 0.0F;
  float yaw_vel = 0.0F;
  float yaw_acc = 0.0F;
  float pitch_vel = 0.0F;
  float pitch_acc = 0.0F;
  uint8_t shoot = 0;
  double hz = 0.0;
  bool hz_override = false;
  double seconds = 0.0;

  try {
    for (int i = 1; i < argc; ++i) {
      const std::string option = argv[i];
      if (option == "--help" || option == "-h") {
        print_usage(argv[0]);
        return 0;
      }
      // 支持位置参数作为串口端口：./nav_gimbal_test /dev/ttyACM0
      if (!option.empty() && option[0] != '-') {
        port = option;
        continue;
      }
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + option);
      const char * value = argv[++i];
      if (option == "--port") port = value;
      else if (option == "--config") config_path = value;
      else if (option == "--yaw") yaw = parse<float>(value, "--yaw");
      else if (option == "--pitch") pitch = parse<float>(value, "--pitch");
      else if (option == "--yaw-vel") yaw_vel = parse<float>(value, "--yaw-vel");
      else if (option == "--yaw-acc") yaw_acc = parse<float>(value, "--yaw-acc");
      else if (option == "--pitch-vel") pitch_vel = parse<float>(value, "--pitch-vel");
      else if (option == "--pitch-acc") pitch_acc = parse<float>(value, "--pitch-acc");
      else if (option == "--shoot") {
        const int value_int = parse<int>(value, "--shoot");
        if (value_int != 0 && value_int != 1) throw std::runtime_error("--shoot must be 0 or 1");
        shoot = static_cast<uint8_t>(value_int);
      } else if (option == "--hz") {
        hz = parse<double>(value, "--hz");
        hz_override = true;
      } else if (option == "--seconds") seconds = parse<double>(value, "--seconds");
      else throw std::runtime_error("unknown option: " + option);
    }

    // 下发频率默认从 yaml 的 tcp_serial_send_rate_hz 读取，--hz 可覆盖。
    if (!hz_override) {
      YAML::Node yaml;
      try {
        yaml = YAML::LoadFile(config_path);
      } catch (const std::exception & e) {
        throw std::runtime_error("failed to load config '" + config_path + "': " + e.what());
      }
      if (!yaml["tcp_serial_send_rate_hz"])
        throw std::runtime_error("tcp_serial_send_rate_hz not found in '" + config_path + "'");
      hz = yaml["tcp_serial_send_rate_hz"].as<double>();
    }

    if (hz <= 0.0) throw std::runtime_error("send frequency must be positive");
    if (seconds < 0.0) throw std::runtime_error("--seconds must be non-negative");

    // 0x5A + 0xA0 + 6 floats + Shoot + 0x0A = 28 bytes.
    uint8_t frame[FRAME_SIZE] = {};
    frame[0] = 0x5A;
    frame[1] = 0xA0;
    put_float(frame, 2, yaw_acc);
    put_float(frame, 6, yaw_vel);
    put_float(frame, 10, yaw);
    put_float(frame, 14, pitch_acc);
    put_float(frame, 18, pitch_vel);
    put_float(frame, 22, pitch);
    frame[26] = static_cast<uint8_t>(0x80 | shoot);  // bit7 enable, bit0 shoot
    frame[27] = 0x0A;

    serial::Serial serial_port(
      port, 921600, serial::Timeout::simpleTimeout(20), serial::eightbits,
      serial::parity_none, serial::stopbits_one, serial::flowcontrol_none);

    std::cout << "opened " << port << " @ 921600 8N1, no flow control\n"
              << "send rate=" << hz << " Hz\n"
              << std::fixed << std::setprecision(6)
              << "yaw = " << yaw << " + " << kYawAmplitudeRad
              << " * sin(2*pi*t/" << kSinePeriodSec << ") rad\n"
              << "pitch=" << pitch << " rad, yaw_vel=" << yaw_vel
              << " rad/s, yaw_acc=" << yaw_acc << " rad/s^2\n"
              << "frame (28 bytes): ";
    for (uint8_t byte : frame)
      std::cout << std::hex << std::setw(2) << std::setfill('0') << static_cast<unsigned>(byte) << ' ';
    std::cout << std::dec << std::setfill(' ') << '\n';

    const auto interval = std::chrono::duration<double>(1.0 / hz);
    const auto start = std::chrono::steady_clock::now();
    uint64_t count = 0;
    auto next_send = start;
    while (seconds == 0.0 || std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < seconds) {
      const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      const float yaw_sine = static_cast<float>(kYawAmplitudeRad * std::sin(2.0 * kPi * t / kSinePeriodSec));
      put_float(frame, 10, yaw + yaw_sine);  // yaw = 中心 + 正弦变化
      serial_port.write(frame, FRAME_SIZE);
      ++count;
      next_send += std::chrono::duration_cast<std::chrono::steady_clock::duration>(interval);
      std::this_thread::sleep_until(next_send);
    }

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "sent=" << count << ", elapsed=" << elapsed << " s, rate="
              << (count / (elapsed > 0.0 ? elapsed : 1.0)) << " Hz\n";
  } catch (const std::exception & error) {
    std::cerr << "nav_gimbal_test: " << error.what() << '\n';
    print_usage(argv[0]);
    return 1;
  }
  return 0;
}
