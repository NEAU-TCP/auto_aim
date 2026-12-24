/// mt_standard_usb.cpp
/// 用 UsbSerial 替代 DM_IMU / CBoard，去掉 buff 模式
/// 改动点用 "// [CHANGED]" 标注

#include <chrono>
#include <opencv2/opencv.hpp>
#include <thread>

#include "io/camera.hpp"
#include "io/usb_serial/usb_serial.hpp"   // [CHANGED] 替换 dm_imu.hpp
#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/multithread/commandgener.hpp"
#include "tasks/auto_aim/multithread/mt_detector.hpp"
#include "tasks/auto_aim/shooter.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
// [CHANGED] 去掉所有 buff 相关 include
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/recorder.hpp"

const std::string keys =
  "{help h usage ? | | 输出命令行参数说明}"
  "{@config-path   | configs/standard3.yaml| yaml配置文件路径 }";

using namespace std::chrono_literals;

int main(int argc, char * argv[])
{
  cv::CommandLineParser cli(argc, argv, keys);
  auto config_path = cli.get<std::string>("@config-path");
  if (cli.has("help") || !cli.has("@config-path")) {
    cli.printMessage();
    return 0;
  }

  tools::Exiter exiter;
  tools::Plotter plotter;
  tools::Recorder recorder;

  io::Camera camera(config_path);

  // [CHANGED] 用 UsbSerial 替代 CBoard，从 YAML 读取串口配置
  io::UsbSerial usb_serial(config_path);

  auto_aim::multithread::MultiThreadDetector detector(config_path);
  auto_aim::Solver solver(config_path);
  auto_aim::Tracker tracker(config_path, solver);
  auto_aim::Aimer aimer(config_path);
  auto_aim::Shooter shooter(config_path);

  // [CHANGED] CommandGener 现在接受 UsbSerial&
  auto_aim::multithread::CommandGener commandgener(shooter, aimer, usb_serial, plotter);

  auto detect_thread = std::thread([&]() {
    cv::Mat img;
    std::chrono::steady_clock::time_point t;

    while (!exiter.exit()) {
      camera.read(img, t);
      detector.push(img, t);
    }
  });

  while (!exiter.exit()) {
    auto [img, armors, t] = detector.debug_pop();

    // [CHANGED] 用 usb_serial.imu_at() 替代 cboard.imu_at()
    Eigen::Quaterniond q = usb_serial.imu_at(t - 1ms);

    solver.set_R_gimbal2world(q);
    Eigen::Vector3d ypr = tools::eulers(solver.R_gimbal2world(), 2, 1, 0);

    auto targets = tracker.track(armors, t);

    // [CHANGED] 用 usb_serial 的固定弹速替代 cboard.bullet_speed
    commandgener.push(targets, t, usb_serial.bullet_speed, ypr);
  }

  detect_thread.join();
  return 0;
}