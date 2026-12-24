#include <fmt/core.h>
#include <chrono>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include "io/camera.hpp"
#include "io/usbserial.hpp"
#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/multithread/commandgener.hpp"
#include "tasks/auto_aim/shooter.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/recorder.hpp"
using namespace std::chrono;

const std::string keys =
  "{help h usage ? |      | 输出命令行参数说明}"
  "{@config-path   | configs/standard3.yaml | 位置参数，yaml配置文件路径 }";

int main(int argc, char * argv[])
{
  cv::CommandLineParser cli(argc, argv, keys);
  auto config_path = cli.get<std::string>(0);
  if (cli.has("help") || config_path.empty()) {
    cli.printMessage();
    return 0;
  }

  tools::Exiter exiter;
  io::USBSerial serial(config_path);
  io::Camera camera(config_path);
  auto_aim::YOLO detector(config_path, false);

  cv::Mat img;
  std::chrono::steady_clock::time_point t;

  const float fx = 3662.8f;
  const float fy = 3651.2f;

  int frame_count = 0;
  auto fps_t = std::chrono::steady_clock::now();

  while (!exiter.exit()) {
    camera.read(img, t);
    if (img.empty()) continue;

    auto armors = detector.detect(img);
    tools::logger()->info("detected: {}", armors.size());

    io::Command command;
    command.control = false;
    command.shoot = false;
    command.yaw = 0;
    command.pitch = 0;

    if (!armors.empty()) {
      auto & armor = armors.front();
      float cx = (armor.points[0].x + armor.points[1].x +
                  armor.points[2].x + armor.points[3].x) / 4.0f;
      float cy = (armor.points[0].y + armor.points[1].y +
                  armor.points[2].y + armor.points[3].y) / 4.0f;

      float img_cx = img.cols / 2.0f;
      float img_cy = img.rows / 2.0f;

      float yaw_err   =  (cx - img_cx) / fx;
      float pitch_err =  (cy - img_cy) / fy;

      tools::logger()->info("yaw_err={:.2f}deg pitch_err={:.2f}deg",
        yaw_err * 57.3f, pitch_err * 57.3f);

      if (std::abs(yaw_err) < 0.52f && std::abs(pitch_err) < 0.52f) {
        command.control = true;
        command.yaw   = yaw_err;
        command.pitch = pitch_err;
      }
    }

    serial.send(command);

    frame_count++;
    auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration<double>(now - fps_t).count() >= 1.0) {
      tools::logger()->info("FPS: {}", frame_count);
      frame_count = 0;
      fps_t = now;
    }

    cv::imshow("auto_aim", img);
    cv::waitKey(1);
  }
  return 0;
}
