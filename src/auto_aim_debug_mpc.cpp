#include <fmt/core.h>

#include <chrono>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <thread>
#include <yaml-cpp/yaml.h>

#include "io/camera.hpp"
#include "io/tcp_serial/tcp_serial.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/recorder.hpp"

const std::string keys =
  "{help h usage ? |                        | 输出命令行参数说明}"
  "{@config-path   | configs/standard3.yaml | 位置参数，yaml配置文件路径 }";

int main(int argc, char * argv[])
{
  tools::Exiter exiter;
  tools::Plotter plotter;
  tools::Recorder recorder;

  cv::CommandLineParser cli(argc, argv, keys);
  auto config_path = cli.get<std::string>(0);
  if (cli.has("help") || config_path.empty()) {
    cli.printMessage();
    return 0;
  }

  io::TcpSerial tcp_serial(config_path);
  io::Camera camera(config_path);

  auto_aim::YOLO yolo(config_path, true);
  auto_aim::Solver solver(config_path);
  auto_aim::Tracker tracker(config_path, solver);
  auto_aim::Planner planner(config_path);

  const auto yaml = YAML::LoadFile(config_path);
  const bool auto_fire = yaml["auto_fire"] ? yaml["auto_fire"].as<bool>() : false;
  const double fire_thresh = yaml["fire_thresh"] ? yaml["fire_thresh"].as<double>() : 0.0035;
  const double yaw_zero_offset =
    yaml["yaw_zero_offset"] ? yaml["yaw_zero_offset"].as<double>() / 57.3 : 0.0;
  const double pitch_zero_offset =
    yaml["pitch_zero_offset"] ? yaml["pitch_zero_offset"].as<double>() / 57.3 : 0.0;
  const double pitch_sign =
    yaml["tcp_serial_pitch_sign"] ? yaml["tcp_serial_pitch_sign"].as<double>() : 1.0;
  const bool record_enable = yaml["record_enable"] ? yaml["record_enable"].as<bool>() : false;
  const auto camera_matrix = yaml["camera_matrix"].as<std::vector<double>>();
  const double cx = camera_matrix[2];
  const double cy = camera_matrix[5];
  cv::Mat img;
  std::chrono::steady_clock::time_point t;
  const auto plot_start = std::chrono::steady_clock::now();
  auto fps_start = std::chrono::steady_clock::now();
  int fps_frames = 0;
  double fps = 0.0;
  while (!exiter.exit()) {
    camera.read(img, t);
    auto q = tcp_serial.imu_at(t);
    if (record_enable) recorder.record(img, q, t);

    solver.set_R_gimbal2world(q);
    auto armors = yolo.detect(img);
    auto targets = tracker.track(armors, t);

    io::GimbalCommand tx;
    auto rx = tcp_serial.latest_state();
    const bool connected = tcp_serial.connected();
    auto plan = targets.empty()
                  ? planner.plan(std::nullopt, rx.bullet_speed)
                  : planner.plan(targets.front(), rx.bullet_speed);
    const bool effective_control = plan.control;
    const bool planner_fire = plan.fire;
    // Judge the fire window using target-to-MPC tracking error.
    const double fire_mpc_yaw_error =
      tools::limit_rad(plan.compensated_target_yaw - plan.yaw);
    const double fire_mpc_pitch_error = plan.compensated_target_pitch - plan.pitch;
    const double fire_mpc_error = std::hypot(fire_mpc_yaw_error, fire_mpc_pitch_error);
    const bool mpc_fire_ok = connected && effective_control && fire_mpc_error < fire_thresh;
    const bool fire_allowed = auto_fire && mpc_fire_ok;
    if (effective_control) {
      tx.yaw = plan.yaw;
      tx.yaw_vel = plan.yaw_vel;
      tx.yaw_acc = plan.yaw_acc;
      tx.pitch = plan.pitch;
      tx.pitch_vel = plan.pitch_vel;
      tx.pitch_acc = plan.pitch_acc;
      tx.gimbal_control = static_cast<uint8_t>(0x80 | (fire_allowed ? 0x01 : 0x00));
    } else if (connected) {
      // No target: release upper control without commanding a new angle.
      tx.yaw = rx.yaw;
      tx.pitch = rx.pitch;
    }
    if (connected) tcp_serial.send(tx);

    {
      auto send_ts = std::chrono::steady_clock::now();
      auto state = tcp_serial.latest_state();
      double vis_age_ms = tools::delta_time(send_ts, t) * 1000.0;

      tools::logger()->info(
        "[SEND] ts={} n_armor={} ctrl={} target_yaw={:.2f}deg target_pitch={:.2f}deg "
        "feedback_yaw={:.2f}deg feedback_pitch={:.2f}deg vis_age={:.1f}ms",
        std::chrono::duration_cast<std::chrono::milliseconds>(send_ts.time_since_epoch()).count(),
        armors.size(),
        effective_control ? 1 : 0,
        tx.yaw * 57.2957795, tx.pitch * 57.2957795,
        state.yaw * 57.2957795, state.pitch * 57.2957795,
        vis_age_ms);

      nlohmann::json plot_data;
      plot_data["t"] = tools::delta_time(send_ts, plot_start);
      plot_data["target_yaw"] = plan.target_yaw;
      plot_data["target_pitch"] = plan.target_pitch;
      plot_data["raw_target_yaw"] = plan.raw_target_yaw;
      plot_data["raw_target_pitch"] = plan.raw_target_pitch;
      plot_data["compensated_target_yaw"] = plan.compensated_target_yaw;
      plot_data["compensated_target_pitch"] = plan.compensated_target_pitch;
      plot_data["mpc_yaw"] = plan.yaw;
      plot_data["mpc_pitch"] = plan.pitch;
      plot_data["mpc_yaw_vel"] = plan.yaw_vel;
      plot_data["mpc_yaw_acc"] = plan.yaw_acc;
      plot_data["mpc_pitch_vel"] = plan.pitch_vel;
      plot_data["mpc_pitch_acc"] = plan.pitch_acc;
      plot_data["tx_yaw"] = tx.yaw;
      plot_data["tx_pitch"] = tx.pitch;
      // Keep fire-control evaluation visible even when auto_fire is disabled.
      // fire_command is the actual bit sent to the lower controller.
      plot_data["fire_control"] = mpc_fire_ok ? 1 : 0;
      plot_data["fire_candidate"] = mpc_fire_ok ? 1 : 0;
      plot_data["fire_command"] = (tx.gimbal_control & 0x01) ? 1 : 0;
      plot_data["auto_fire_enabled"] = auto_fire ? 1 : 0;
      plot_data["planner_fire"] = planner_fire ? 1 : 0;
      plot_data["fire_mpc_yaw_error"] = fire_mpc_yaw_error;
      plot_data["fire_mpc_pitch_error"] = fire_mpc_pitch_error;
      plot_data["fire_mpc_error"] = fire_mpc_error;
      plot_data["fire_mpc_yaw"] = plan.yaw;
      plot_data["fire_mpc_pitch"] = plan.pitch;
      plot_data["feedback_yaw"] = state.yaw;
      plot_data["feedback_pitch"] = state.pitch;
      plot_data["yaw_error"] = tools::limit_rad(tx.yaw - state.yaw);
      plot_data["pitch_error"] = tx.pitch - state.pitch;
      plot_data["yaw_vel"] = state.yaw_vel;
      plot_data["pitch_vel"] = state.pitch_vel;
      plot_data["control"] = effective_control ? 1 : 0;
      plot_data["n_armor"] = armors.size();
      plot_data["vis_age_ms"] = vis_age_ms;
      plot_data["fps"] = fps;

      // Target/EKF diagnostics. Keep these separate from the command signals so
      // a recorded plot can distinguish detector noise from filter or control issues.
      plot_data["target_valid"] = targets.empty() ? 0 : 1;
      plot_data["target_ekf_x"] = 0.0;
      plot_data["target_ekf_vx"] = 0.0;
      plot_data["target_ekf_y"] = 0.0;
      plot_data["target_ekf_vy"] = 0.0;
      plot_data["target_ekf_z"] = 0.0;
      plot_data["target_ekf_vz"] = 0.0;
      plot_data["target_ekf_angle"] = 0.0;
      plot_data["target_ekf_w"] = 0.0;
      plot_data["target_ekf_yaw"] = 0.0;
      plot_data["target_ekf_pitch"] = 0.0;
      plot_data["target_ekf_distance"] = 0.0;
      plot_data["raw_target_yaw"] = 0.0;
      plot_data["raw_target_pitch"] = 0.0;
      plot_data["raw_target_distance"] = 0.0;
      plot_data["ekf_residual_yaw"] = 0.0;
      plot_data["ekf_residual_pitch"] = 0.0;
      plot_data["ekf_residual_distance"] = 0.0;
      plot_data["ekf_residual_angle"] = 0.0;
      plot_data["ekf_nis"] = 0.0;
      plot_data["ekf_nees"] = 0.0;
      plot_data["ekf_nis_fail_rate"] = 0.0;
      plot_data["pitch_ref_error"] = plan.target_pitch - plan.pitch;
      if (!targets.empty()) {
        const auto & target = targets.front();
        const auto x = target.ekf_x();
        plot_data["target_ekf_x"] = x[0];
        plot_data["target_ekf_vx"] = x[1];
        plot_data["target_ekf_y"] = x[2];
        plot_data["target_ekf_vy"] = x[3];
        plot_data["target_ekf_z"] = x[4];
        plot_data["target_ekf_vz"] = x[5];
        plot_data["target_ekf_angle"] = x[6];
        plot_data["target_ekf_w"] = x[7];
        const Eigen::Vector3d ekf_position{x[0], x[2], x[4]};
        const auto ekf_ypd = tools::xyz2ypd(ekf_position);
        plot_data["target_ekf_yaw"] = ekf_ypd[0];
        plot_data["target_ekf_pitch"] = ekf_ypd[1];
        plot_data["target_ekf_distance"] = ekf_ypd[2];

        const auto & ekf_data = target.ekf().data;
        plot_data["ekf_residual_yaw"] = ekf_data.at("residual_yaw");
        plot_data["ekf_residual_pitch"] = ekf_data.at("residual_pitch");
        plot_data["ekf_residual_distance"] = ekf_data.at("residual_distance");
        plot_data["ekf_residual_angle"] = ekf_data.at("residual_angle");
        plot_data["ekf_nis"] = ekf_data.at("nis");
        plot_data["ekf_nees"] = ekf_data.at("nees");
        plot_data["ekf_nis_fail_rate"] = ekf_data.at("recent_nis_failures");

        // Match the same target type/name used by Tracker and expose the raw
        // world-frame PnP measurement before it enters the EKF.
        for (const auto & armor : armors) {
          if (armor.name != target.name || armor.type != target.armor_type) continue;
          const auto raw_ypd = tools::xyz2ypd(armor.xyz_in_world);
          plot_data["raw_target_yaw"] = raw_ypd[0];
          plot_data["raw_target_pitch"] = raw_ypd[1];
          plot_data["raw_target_distance"] = raw_ypd[2];
          break;
        }
      }
      plotter.plot(plot_data);
    }
    static int dbg_frame = 0;
    dbg_frame++;

    // 绘制检测角点
    for (const auto & armor : armors) {
      for (const auto & p : armor.points) {
        cv::circle(img, p, 4, {0, 255, 255}, -1);
      }
    }

    if (!targets.empty()) {
      auto target = targets.front();

      // 调试：输出整车观测原始数据 + 云台角度
      if (dbg_frame % 30 == 0) {
        auto xyzalist = target.armor_xyza_list();
        if (!xyzalist.empty()) {
          // EKF 状态
          std::string yaws;
          for (size_t i = 0; i < xyzalist.size(); i++) {
            yaws += fmt::format("{}:{:.0f} ", i, xyzalist[i][3] * 57.3);
          }
          auto & d = xyzalist[std::min(size_t(2), xyzalist.size()-1)];
          // 原始 solvePnP 观测 (取第一个匹配的 armor)
          std::string raw_xyz = "N/A";
          for (const auto & a : armors) {
            if (a.name == target.name && a.type == target.armor_type) {
              raw_xyz = fmt::format("[{:.3f} {:.3f} {:.3f}] ypr=[{:.1f} {:.1f} {:.1f}]",
                                    a.xyz_in_world[0], a.xyz_in_world[1], a.xyz_in_world[2],
                                    a.ypr_in_world[0]*57.3, a.ypr_in_world[1]*57.3, a.ypr_in_world[2]*57.3);
              break;
            }
          }
          auto rx = tcp_serial.latest_state();
          auto R_gw = solver.R_gimbal2world();
          auto gimbal_ypr = tools::eulers(R_gw, 2, 1, 0);
          auto ekf_x = target.ekf_x();
          //tools::logger()->info(
            //"[OBS] EKF xyz=[{:.3f} {:.3f} {:.3f}] yaws=[{}] dist={:.2f}m | raw={} | gimbal: feedback_yaw={:.1f}° feedback_pitch={:.2f}rad Rgw_ypr=[{:.1f} {:.1f} {:.1f}]° | r1={:.3f} r2={:.3f} h={:.3f}",
            //d[0], d[1], d[2], yaws,
            //std::sqrt(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]),
            //raw_xyz,
            //rx.yaw, rx.pitch,
            //gimbal_ypr[0] * 57.3, gimbal_ypr[1] * 57.3, gimbal_ypr[2] * 57.3,
            //ekf_x[8], ekf_x[9], ekf_x[10]);
        }
      }


      // 当前帧target更新后 (Rz180下暂不加π补偿)
      std::vector<Eigen::Vector4d> armor_xyza_list = target.armor_xyza_list();
      for (const Eigen::Vector4d & xyza : armor_xyza_list) {
        auto image_points =
          solver.reproject_armor(xyza.head(3), xyza[3], target.armor_type, target.name);
        tools::draw_points(img, image_points, {0, 255, 0});
      }

      // MPC选择的最终目标点：红色标记。
      const auto & aim_xyza = planner.debug_xyza;
      auto aim_image_points = solver.reproject_armor(
        aim_xyza.head(3), aim_xyza[3], target.armor_type, target.name);
      tools::draw_points(img, aim_image_points, {0, 0, 255});

      // Project the predicted projectile impact at the target's horizontal
      // range using the MPC pitch command and measured muzzle speed.
      double bullet_speed = rx.bullet_speed;
      if (bullet_speed < 10.0 || bullet_speed > 25.0) bullet_speed = 22.0;
      const double horizontal_distance = aim_xyza.head<2>().norm();
      const double pitch_offset = yaml["pitch_offset"] ? yaml["pitch_offset"].as<double>() / 57.3 : 0.0;
      const double pitch_zero_offset =
        yaml["pitch_zero_offset"] ? yaml["pitch_zero_offset"].as<double>() / 57.3 : 0.0;
      const double launch_elevation = -(plan.pitch + pitch_offset + pitch_zero_offset);
      const double cos_elevation = std::cos(launch_elevation);
      if (plan.control && horizontal_distance > 1e-3 && std::abs(cos_elevation) > 1e-3) {
        constexpr double gravity = 9.7833;
        const double impact_z =
          horizontal_distance * std::tan(launch_elevation) -
          gravity * horizontal_distance * horizontal_distance /
            (2.0 * bullet_speed * bullet_speed * cos_elevation * cos_elevation);
        const Eigen::Vector3d impact_world(aim_xyza.x(), aim_xyza.y(), impact_z);
        auto impact_pixels = solver.world2pixel(
          {cv::Point3f(static_cast<float>(impact_world.x()), static_cast<float>(impact_world.y()),
                       static_cast<float>(impact_world.z()))});
        if (!impact_pixels.empty()) {
          cv::drawMarker(img, impact_pixels.front(), {255, 0, 255}, cv::MARKER_TILTED_CROSS, 24, 2);
        }
      }
    }

    cv::drawMarker(
      img, cv::Point2f(static_cast<float>(cx), static_cast<float>(cy)), {0, 0, 255},
      cv::MARKER_CROSS, 30, 2);
    cv::Mat display;
    cv::rotate(img, display, cv::ROTATE_180);  // 显示时把画面正过来
    cv::resize(display, display, {}, 0.5, 0.5);
    ++fps_frames;
    const auto now = std::chrono::steady_clock::now();
    const double fps_elapsed = tools::delta_time(now, fps_start);
    if (fps_elapsed >= 1.0) {
      fps = static_cast<double>(fps_frames) / fps_elapsed;
      tools::logger()->info("FPS: {:.1f}", fps);
      fps_frames = 0;
      fps_start = now;
    }
    tools::draw_text(display, fmt::format("FPS: {:.1f}", fps), {20, 35}, {0, 255, 0}, 0.8, 2);
    cv::imshow("reprojection", display);
    auto key = cv::waitKey(1);
    if (key == 'q') break;
  }

  // 退出时显式关闭上位机云台控制。
  if (tcp_serial.connected()) {
    const auto final_state = tcp_serial.latest_state();
    io::GimbalCommand final_command;
    final_command.yaw = final_state.yaw;
    final_command.pitch = final_state.pitch;
    final_command.gimbal_control = 0;
    tcp_serial.send(final_command);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }

  return 0;
}
