#include <serial/serial.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <string>

namespace
{
constexpr size_t TX_SIZE = 28;
constexpr uint8_t TX_HEAD = 0x5A;
constexpr uint8_t TX_TYPE = 0xA0;
constexpr uint8_t TX_TAIL = 0x0A;

std::array<uint8_t, TX_SIZE> make_frame(bool fire)
{
  std::array<uint8_t, TX_SIZE> frame{};
  frame[0] = TX_HEAD;
  frame[1] = TX_TYPE;
  // Bytes 2-25 are six little-endian float fields, left at zero. Bit 7 is
  // intentionally clear so this test does not enable upper gimbal control.
  frame[26] = fire ? 0x01 : 0x00;
  frame[27] = TX_TAIL;
  return frame;
}
}  // namespace

int main(int argc, char ** argv)
{
  if (argc < 2 || argc > 3) {
    std::cerr << "Usage: fire_test <serial-port> [fire: 0|1]\n"
                 "Sends one 28-byte A0 frame; fire defaults to 0.\n"
                 "WARNING: fire=1 may activate the lower-controller firing output.\n";
    return 2;
  }

  const std::string port = argv[1];
  const std::string fire_arg = argc == 3 ? argv[2] : "0";
  if (fire_arg != "0" && fire_arg != "1") {
    std::cerr << "fire must be 0 or 1\n";
    return 2;
  }
  const bool fire = fire_arg == "1";
  if (fire) {
    std::cerr << "Confirm the launcher is unloaded or physically isolated before testing.\n";
  }

  try {
    serial::Serial serial_port;
    serial_port.setPort(port);
    serial_port.setBaudrate(921600);
    serial_port.setBytesize(serial::eightbits);
    serial_port.setParity(serial::parity_none);
    serial_port.setStopbits(serial::stopbits_one);
    serial_port.setFlowcontrol(serial::flowcontrol_none);
    auto timeout = serial::Timeout::simpleTimeout(100);
    serial_port.setTimeout(timeout);
    serial_port.open();

    const auto frame = make_frame(fire);
    const size_t written = serial_port.write(frame.data(), frame.size());
    serial_port.flush();
    serial_port.close();

    std::cout << "sent=" << written << "/" << frame.size() << " bytes"
              << " gimbal_control=0x" << std::hex << static_cast<unsigned>(frame[26])
              << std::dec << " (fire=" << (fire ? 1 : 0) << ", upper_control=0)\n";
    return written == frame.size() ? 0 : 1;
  } catch (const std::exception & error) {
    std::cerr << "fire_test: " << error.what() << '\n';
    return 1;
  }
}
