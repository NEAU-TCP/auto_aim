#include <mcap/mcap.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

struct Stat
{
  double first = 0.0;
  double last = 0.0;
  double min = std::numeric_limits<double>::infinity();
  double max = -std::numeric_limits<double>::infinity();
  size_t count = 0;

  void add(double value)
  {
    if (count == 0) first = value;
    last = value;
    min = std::min(min, value);
    max = std::max(max, value);
    ++count;
  }
};

int main(int argc, char ** argv)
{
  if (argc != 2) return 2;

  mcap::McapReader reader;
  auto status = reader.open(argv[1]);
  if (!status.ok()) {
    std::cerr << status.message << '\n';
    return 1;
  }
  auto summary = reader.readSummary(mcap::ReadSummaryMethod::AllowFallbackScan);
  if (!summary.ok()) std::cerr << summary.message << '\n';

  Stat t, target_yaw, feedback_yaw, feedback_yaw_command_frame;
  Stat target_pitch, feedback_pitch;
  Stat raw_target_yaw, raw_target_pitch, raw_target_distance;
  Stat target_ekf_yaw, target_ekf_pitch, target_ekf_distance, target_ekf_z, target_ekf_vz;
  Stat target_ekf_x, target_ekf_y;
  Stat target_ekf_w, ekf_nis, ekf_residual_pitch, mpc_pitch, tx_pitch;
  Stat yaw_error, pitch_error, yaw_vel, pitch_vel, vis_age_ms;
  Stat target_yaw_rate, feedback_yaw_rate;
  size_t messages = 0;
  size_t controlled = 0;
  size_t brake_hold_samples = 0;
  int previous_control = -1;
  int previous_armor_count = -1;
  int previous_brake_hold = -1;
  double previous_t = 0.0;
  double previous_target_yaw = 0.0;
  double previous_feedback_yaw_command_frame = 0.0;
  bool have_previous_sample = false;
  size_t target_rate_over_1 = 0;
  size_t target_rate_over_2 = 0;
  size_t target_rate_over_4 = 0;
  size_t printed_fast_rate = 0;

  for (const auto & view : reader.readMessages()) {
    ++messages;

    nlohmann::json data;
    try {
      data = nlohmann::json::parse(std::string(
        reinterpret_cast<const char *>(view.message.data), view.message.dataSize));
    } catch (...) {
      continue;
    }

    if (messages == 1) {
      std::cout << "keys:";
      for (auto it = data.begin(); it != data.end(); ++it) std::cout << ' ' << it.key();
      std::cout << '\n';
    }

    auto add = [&](const char * key, Stat & stat) {
      if (data.contains(key) && data[key].is_number()) stat.add(data[key].get<double>());
    };
    add("t", t);
    add("target_yaw", target_yaw);
    add("feedback_yaw", feedback_yaw);
    add("feedback_yaw_command_frame", feedback_yaw_command_frame);
    add("target_pitch", target_pitch);
    add("feedback_pitch", feedback_pitch);
    add("raw_target_yaw", raw_target_yaw);
    add("raw_target_pitch", raw_target_pitch);
    add("raw_target_distance", raw_target_distance);
    add("target_ekf_x", target_ekf_x);
    add("target_ekf_y", target_ekf_y);
    add("target_ekf_z", target_ekf_z);
    add("target_ekf_vz", target_ekf_vz);
    add("target_ekf_w", target_ekf_w);
    add("ekf_nis", ekf_nis);
    add("ekf_residual_pitch", ekf_residual_pitch);
    add("mpc_pitch", mpc_pitch);
    add("tx_pitch", tx_pitch);
    if (data.contains("target_ekf_x") && data.contains("target_ekf_y") &&
        data.contains("target_ekf_z")) {
      const double px = data.value("target_ekf_x", 0.0);
      const double py = data.value("target_ekf_y", 0.0);
      const double pz = data.value("target_ekf_z", 0.0);
      target_ekf_yaw.add(std::atan2(py, px));
      target_ekf_pitch.add(std::atan2(pz, std::hypot(px, py)));
      target_ekf_distance.add(std::sqrt(px * px + py * py + pz * pz));
    }
    add("yaw_error", yaw_error);
    add("pitch_error", pitch_error);
    add("yaw_vel", yaw_vel);
    add("pitch_vel", pitch_vel);
    add("vis_age_ms", vis_age_ms);

    const double current_t = data.value("t", 0.0);
    const double current_target_yaw = data.value("target_yaw", 0.0);
    const double current_feedback_yaw_command_frame =
      data.value("feedback_yaw_command_frame", current_target_yaw - data.value("yaw_error", 0.0));
    if (have_previous_sample) {
      const double dt = current_t - previous_t;
      if (dt > 1e-6) {
        const double target_rate = (current_target_yaw - previous_target_yaw) / dt;
        target_yaw_rate.add(target_rate);
        feedback_yaw_rate.add(
          (current_feedback_yaw_command_frame - previous_feedback_yaw_command_frame) / dt);
        if (std::abs(target_rate) > 1.0) ++target_rate_over_1;
        if (std::abs(target_rate) > 2.0) ++target_rate_over_2;
        if (std::abs(target_rate) > 4.0) ++target_rate_over_4;
        if (std::abs(target_rate) > 2.0 && printed_fast_rate < 20) {
          std::cout << std::fixed << std::setprecision(6)
                    << "FAST_TARGET_RATE t=" << current_t
                    << " dt=" << dt
                    << " target_rate=" << target_rate
                    << " target_yaw=" << current_target_yaw
                    << " feedback_yaw_command_frame=" << current_feedback_yaw_command_frame
                    << " yaw_error=" << data.value("yaw_error", 0.0)
                    << " n_armor=" << data.value("n_armor", 0)
                    << '\n';
          ++printed_fast_rate;
        }
      }
    }
    previous_t = current_t;
    previous_target_yaw = current_target_yaw;
    previous_feedback_yaw_command_frame = current_feedback_yaw_command_frame;
    have_previous_sample = true;

    const int control = data.value("control", 0);
    const int armor_count = data.value("n_armor", 0);
    const int brake_hold = data.value("brake_hold", 0);
    if (control) ++controlled;
    if (brake_hold) ++brake_hold_samples;

    if (control != previous_control || armor_count != previous_armor_count ||
        brake_hold != previous_brake_hold) {
      std::cout << std::fixed << std::setprecision(6)
                << "EVENT t=" << data.value("t", 0.0)
                << " control=" << control
                << " hold=" << brake_hold
                << " n_armor=" << armor_count
                << " target_yaw=" << data.value("target_yaw", 0.0)
                << " feedback_yaw=" << data.value("feedback_yaw", 0.0)
                << " feedback_yaw_command_frame=" << current_feedback_yaw_command_frame
                << " yaw_error=" << data.value("yaw_error", 0.0)
                << " yaw_vel=" << data.value("yaw_vel", 0.0)
                << " target_pitch=" << data.value("target_pitch", 0.0)
                << " feedback_pitch=" << data.value("feedback_pitch", 0.0)
                << " pitch_error=" << data.value("pitch_error", 0.0) << '\n';
      previous_control = control;
      previous_armor_count = armor_count;
      previous_brake_hold = brake_hold;
    }
  }

  auto print = [](const char * name, const Stat & stat) {
    std::cout << std::fixed << std::setprecision(6)
              << name << " first=" << stat.first
              << " last=" << stat.last
              << " min=" << stat.min
              << " max=" << stat.max
              << " count=" << stat.count << '\n';
  };

  std::cout << "messages=" << messages
            << " controlled=" << controlled
            << " brake_hold_samples=" << brake_hold_samples
            << " target_rate_abs_gt_1=" << target_rate_over_1
            << " target_rate_abs_gt_2=" << target_rate_over_2
            << " target_rate_abs_gt_4=" << target_rate_over_4 << '\n';
  print("t", t);
  print("target_yaw", target_yaw);
  print("feedback_yaw", feedback_yaw);
  print("feedback_yaw_command_frame", feedback_yaw_command_frame);
  print("target_yaw_rate", target_yaw_rate);
  print("feedback_yaw_rate", feedback_yaw_rate);
  print("target_pitch", target_pitch);
  print("feedback_pitch", feedback_pitch);
  print("yaw_error", yaw_error);
  print("pitch_error", pitch_error);
  print("raw_target_yaw", raw_target_yaw);
  print("raw_target_pitch", raw_target_pitch);
  print("raw_target_distance", raw_target_distance);
  print("target_ekf_yaw", target_ekf_yaw);
  print("target_ekf_pitch", target_ekf_pitch);
  print("target_ekf_distance", target_ekf_distance);
  print("target_ekf_z", target_ekf_z);
  print("target_ekf_vz", target_ekf_vz);
  print("target_ekf_w", target_ekf_w);
  print("ekf_nis", ekf_nis);
  print("ekf_residual_pitch", ekf_residual_pitch);
  print("mpc_pitch", mpc_pitch);
  print("tx_pitch", tx_pitch);
  print("yaw_vel", yaw_vel);
  print("pitch_vel", pitch_vel);
  print("vis_age_ms", vis_age_ms);
}
