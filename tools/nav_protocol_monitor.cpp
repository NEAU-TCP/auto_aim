#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <termios.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
namespace
{
constexpr size_t FRAME_SIZE = 46;
constexpr float YAW_FEEDBACK_SCALE = 57.3F;
constexpr std::array<uint8_t, 4> TAIL{0xF5, 0x00, 0xAA, 0x0A};
std::atomic<bool> running{true};

void stop(int)
{
  running = false;
}

uint32_t read_u32_le(const uint8_t * p)
{
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

float read_f32_le(const uint8_t * p)
{
  const uint32_t bits = read_u32_le(p);
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

struct Packet
{
  std::array<float, 4> q{};
  float yaw_rate = 0;
  float yaw = 0;
  float pitch_rate = 0;
  float pitch = 0;
  float bullet_speed = 0;
  uint32_t tick_ms = 0;
  uint8_t mode = 0;
};

bool decode(const std::array<uint8_t, FRAME_SIZE> & frame, Packet & packet)
{
  if (frame[0] != 0x5A || !std::equal(TAIL.begin(), TAIL.end(), frame.begin() + 42))
    return false;

  for (size_t i = 0; i < 4; ++i) packet.q[i] = read_f32_le(frame.data() + 1 + i * 4);
  packet.yaw_rate = read_f32_le(frame.data() + 17) * YAW_FEEDBACK_SCALE;
  packet.yaw = read_f32_le(frame.data() + 21) * YAW_FEEDBACK_SCALE;
  packet.pitch_rate = read_f32_le(frame.data() + 25);
  packet.pitch = read_f32_le(frame.data() + 29);
  packet.bullet_speed = read_f32_le(frame.data() + 33);
  packet.tick_ms = read_u32_le(frame.data() + 37);
  packet.mode = frame[41];

  for (float value : packet.q)
    if (!std::isfinite(value)) return false;
  return std::isfinite(packet.yaw_rate) && std::isfinite(packet.yaw) &&
         std::isfinite(packet.pitch_rate) && std::isfinite(packet.pitch) &&
         std::isfinite(packet.bullet_speed);
}

speed_t baud_constant(unsigned baud)
{
  switch (baud) {
    case 921600: return B921600;
    default: throw std::runtime_error("only 921600 baud is configured by this monitor");
  }
}

int open_serial(const std::string & port)
{
  const int fd = open(port.c_str(), O_RDONLY | O_NOCTTY | O_NONBLOCK);
  if (fd < 0) throw std::runtime_error("open " + port + ": " + std::strerror(errno));

  termios options{};
  if (tcgetattr(fd, &options) != 0) {
    const std::string error = std::strerror(errno);
    close(fd);
    throw std::runtime_error("tcgetattr: " + error);
  }
  cfmakeraw(&options);
  const auto baud = baud_constant(921600);
  cfsetispeed(&options, baud);
  cfsetospeed(&options, baud);
  options.c_cflag &= ~(PARENB | CSTOPB | CSIZE | CRTSCTS);
  options.c_cflag |= (CS8 | CLOCAL | CREAD);
  options.c_cc[VMIN] = 0;
  options.c_cc[VTIME] = 1;
  if (tcsetattr(fd, TCSANOW, &options) != 0) {
    const std::string error = std::strerror(errno);
    close(fd);
    throw std::runtime_error("tcsetattr: " + error);
  }
  tcflush(fd, TCIFLUSH);
  return fd;
}

}  // namespace

int main(int argc, char ** argv)
try {
  const std::string port = argc > 1 ? argv[1] : "/dev/ttyACM0";
  std::signal(SIGINT, stop);
  std::signal(SIGTERM, stop);

  const int fd = open_serial(port);
  std::cerr << "Listening on " << port << " @ 921600 8N1, no flow control. Ctrl-C to stop.\n";

  std::deque<std::chrono::steady_clock::time_point> arrivals;
  std::array<uint8_t, FRAME_SIZE> frame{};
  size_t used = 0;
  uint64_t valid_count = 0;
  uint64_t bad_count = 0;
  auto last_report = std::chrono::steady_clock::now();
  Packet latest{};

  while (running) {
    uint8_t byte = 0;
    const ssize_t n = read(fd, &byte, 1);
    if (n < 0 && errno != EAGAIN && errno != EINTR) {
      throw std::runtime_error("serial read: " + std::string(std::strerror(errno)));
    }
    if (n == 1) {
      if (used == 0) {
        if (byte == 0x5A) frame[used++] = byte;
      } else {
        frame[used++] = byte;
        if (used == FRAME_SIZE) {
          Packet packet;
          if (decode(frame, packet)) {
            latest = packet;
            ++valid_count;
            const auto now = std::chrono::steady_clock::now();
            arrivals.push_back(now);
            while (!arrivals.empty() && now - arrivals.front() > std::chrono::seconds(1))
              arrivals.pop_front();
          } else {
            ++bad_count;
          }
          used = 0;
        }
      }
    } else {
      usleep(1000);
    }

    const auto now = std::chrono::steady_clock::now();
    if (now - last_report >= std::chrono::seconds(1)) {
      const double hz = static_cast<double>(arrivals.size());
      std::cout << std::fixed << std::setprecision(6)
                << "valid=" << valid_count << " bad=" << bad_count << " rate=" << std::setprecision(1)
                << hz << " Hz  " << std::setprecision(5)
                << "q=[" << latest.q[0] << ", " << latest.q[1] << ", " << latest.q[2] << ", "
                << latest.q[3] << "]  yaw_rate=" << latest.yaw_rate << " rad/s  yaw=" << latest.yaw
                << " rad  pitch_rate=" << latest.pitch_rate << " rad/s  pitch=" << latest.pitch
                << " rad  bullet_speed=" << latest.bullet_speed << " m/s  tick=" << latest.tick_ms
                << " ms  mode=" << static_cast<unsigned>(latest.mode) << '\n';
      std::cout.flush();
      last_report = now;
    }
  }

  close(fd);
  return 0;
} catch (const std::exception & e) {
  std::cerr << "nav_protocol_monitor: " << e.what() << '\n';
  return 1;
}
