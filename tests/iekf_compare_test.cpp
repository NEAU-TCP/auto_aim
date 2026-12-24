#include <Eigen/Dense>
#include <fmt/core.h>
#include <yaml-cpp/yaml.h>

#include <cmath>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/extended_kalman_filter.hpp"
#include "tools/iekf/iesekf.hpp"
#include "tools/exiter.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"

const std::string keys =
  "{help h usage ? |                   | 输出命令行参数说明 }"
  "{config-path c  | configs/standard3.yaml | yaml配置文件的路径}"
  "{start-index s  | 0                 | 视频起始帧下标    }"
  "{end-index e    | 0                 | 视频结束帧下标    }"
  "{display d      | true             | 是否显示EKF和IEKF窗口}"
  "{shtech-init i  | true             | 使用SHtech的IEKF初始化方式}"
  "{@input-path    | records/2026-10-18_14-27-19  | avi和txt文件的路径}";

namespace
{
using State = Eigen::Matrix<double, 11, 1>;
using Covariance = Eigen::Matrix<double, 11, 11>;
using Measurement = Eigen::Matrix<double, 4, 1>;
using MeasurementCovariance = Eigen::Matrix<double, 4, 4>;
using Jacobian = Eigen::Matrix<double, 4, 11>;

struct Model
{
  auto add() const
  {
    return [](const State & a, const State & b) {
      State c = a + b;
      c[6] = tools::limit_rad(c[6]);
      return c;
    };
  }

  auto subtract() const
  {
    return [](const State & a, const State & b) {
      State c = a - b;
      c[6] = tools::limit_rad(c[6]);
      return c;
    };
  }

  Eigen::Vector3d armor_xyz(const State & x, int id, int armor_num) const
  {
    const auto angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num);
    const bool use_l_h = armor_num == 4 && (id == 1 || id == 3);
    const auto r = use_l_h ? x[8] + x[9] : x[8];
    return {x[0] - r * std::cos(angle), x[2] - r * std::sin(angle),
            use_l_h ? x[4] + x[10] : x[4]};
  }

  Jacobian h_jacobian(const State & x, int id, int armor_num) const
  {
    const auto angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num);
    const bool use_l_h = armor_num == 4 && (id == 1 || id == 3);
    const auto r = use_l_h ? x[8] + x[9] : x[8];
    const auto dx_da = r * std::sin(angle);
    const auto dy_da = -r * std::cos(angle);
    const auto dx_dr = -std::cos(angle);
    const auto dy_dr = -std::sin(angle);
    const auto dx_dl = use_l_h ? -std::cos(angle) : 0.0;
    const auto dy_dl = use_l_h ? -std::sin(angle) : 0.0;
    const auto dz_dh = use_l_h ? 1.0 : 0.0;
    Eigen::Matrix<double, 3, 11> xyz_h;
    xyz_h << 1, 0, 0, 0, 0, 0, dx_da, 0, dx_dr, dx_dl, 0,
      0, 0, 1, 0, 0, 0, dy_da, 0, dy_dr, dy_dl, 0,
      0, 0, 0, 0, 1, 0, 0, 0, 0, 0, dz_dh;
    const auto xyz = armor_xyz(x, id, armor_num);
    const auto ypd_h = tools::xyz2ypd_jacobian(xyz);
    Jacobian h = Jacobian::Zero();
    h.block<3, 11>(0, 0) = ypd_h * xyz_h;
    h(3, 6) = 1.0;
    return h;
  }

  State initial(const auto_aim::Armor & armor, double radius, int armor_num) const
  {
    const auto & xyz = armor.xyz_in_world;
    const auto & ypr = armor.ypr_in_world;
    State x;
    x << xyz[0] + radius * std::cos(ypr[0]), 0, xyz[1] + radius * std::sin(ypr[0]), 0,
      xyz[2], 0, ypr[0], 0, radius, 0, 0;
    return x;
  }

  Eigen::VectorXd p0(const auto_aim::Armor & armor) const
  {
    if (armor.name == auto_aim::ArmorName::outpost)
      return Eigen::VectorXd{{1, 64, 1, 64, 1, 81, 0.4, 100, 1e-4, 0, 0}};
    if (armor.name == auto_aim::ArmorName::base)
      return Eigen::VectorXd{{1, 64, 1, 64, 1, 64, 0.4, 100, 1e-4, 0, 0}};
    return Eigen::VectorXd{{1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1}};
  }

  int armor_num(const auto_aim::Armor & armor) const
  {
    if (armor.name == auto_aim::ArmorName::outpost || armor.name == auto_aim::ArmorName::base)
      return 3;
    return 4;
  }

  double radius(const auto_aim::Armor & armor) const
  {
    if (armor.name == auto_aim::ArmorName::outpost) return 0.2765;
    if (armor.name == auto_aim::ArmorName::base) return 0.3205;
    return 0.2;
  }

  int match_id(const State & x, const auto_aim::Armor & armor, int armor_count) const
  {
    std::vector<std::pair<Eigen::Vector4d, int>> candidates;
    candidates.reserve(armor_count);
    double best_error = std::numeric_limits<double>::max();
    for (int id = 0; id < armor_count; ++id) {
      const auto xyz = armor_xyz(x, id, armor_count);
      candidates.push_back({
        {xyz[0], xyz[1], xyz[2], tools::limit_rad(x[6] + id * 2 * CV_PI / armor_count)}, id});
    }
    std::sort(
      candidates.begin(), candidates.end(), [](const std::pair<Eigen::Vector4d, int> & a,
                                               const std::pair<Eigen::Vector4d, int> & b) {
        return tools::xyz2ypd(a.first.head<3>())[2] < tools::xyz2ypd(b.first.head<3>())[2];
      });

    int best_id = candidates.front().second;
    const int candidate_count = std::min(3, armor_count);
    for (int i = 0; i < candidate_count; ++i) {
      const auto & candidate = candidates[i];
      const auto ypd = tools::xyz2ypd(candidate.first.head<3>());
      const auto angle = candidate.first[3];
      const auto error = std::abs(tools::limit_rad(armor.ypr_in_world[0] - angle)) +
                         std::abs(tools::limit_rad(armor.ypd_in_world[0] - ypd[0]));
      if (error < best_error) {
        best_error = error;
        best_id = candidate.second;
      }
    }
    return best_id;
  }

  Measurement observe(const State & x, int id, int armor_count) const
  {
    const auto xyz = armor_xyz(x, id, armor_count);
    const auto ypd = tools::xyz2ypd(xyz);
    return {ypd[0], ypd[1], ypd[2], tools::limit_rad(x[6] + id * 2 * CV_PI / armor_count)};
  }

  MeasurementCovariance measurement_noise(const Measurement & z, double delta_angle) const
  {
    MeasurementCovariance r = MeasurementCovariance::Zero();
    // Keep the measurement covariance identical to Target::update_ypda().
    r.diagonal() << 4e-3, 4e-3, std::log(std::abs(delta_angle) + 1) + 1,
      std::log(std::abs(z[2]) + 1) / 200 + 9e-2;
    return r;
  }

  Covariance process_noise(bool is_outpost, double dt) const
  {
    const double v1 = is_outpost ? 10.0 : 100.0;
    const double v2 = is_outpost ? 0.1 : 400.0;
    const double a = std::pow(dt, 4) / 4;
    const double b = std::pow(dt, 3) / 2;
    const double c = dt * dt;
    Covariance q = Covariance::Zero();
    for (int i : {0, 2, 4}) {
      q(i, i) = a * v1;
      q(i, i + 1) = q(i + 1, i) = b * v1;
      q(i + 1, i + 1) = c * v1;
    }
    q(6, 6) = a * v2;
    q(6, 7) = q(7, 6) = b * v2;
    q(7, 7) = c * v2;
    return q;
  }
};

struct GimbalSample
{
  double t;
  Eigen::Quaterniond q;
};

bool parse_bool(const std::string & value)
{
  return value == "true" || value == "True" || value == "TRUE" || value == "1";
}

bool read_sample(std::ifstream & file, GimbalSample & sample)
{
  double w, x, y, z;
  if (!(file >> sample.t >> w >> x >> y >> z)) return false;
  sample.q = Eigen::Quaterniond(w, x, y, z);
  return true;
}

double norm_position(const State & x, const Measurement & z, const Model & model, int id, int n)
{
  return (model.armor_xyz(x, id, n) - tools::ypd2xyz(z.head<3>())).norm();
}

struct ErrorSummary
{
  std::vector<double> values;

  void add(double value) { values.push_back(value); }

  double mean() const
  {
    if (values.empty()) return 0.0;
    return std::accumulate(values.begin(), values.end(), 0.0) / values.size();
  }

  double rmse() const
  {
    if (values.empty()) return 0.0;
    double sum = 0.0;
    for (const auto value : values) sum += value * value;
    return std::sqrt(sum / values.size());
  }

  double percentile(double p) const
  {
    if (values.empty()) return 0.0;
    auto sorted = values;
    std::sort(sorted.begin(), sorted.end());
    const auto index = static_cast<size_t>(p * (sorted.size() - 1));
    return sorted[index];
  }

  double max() const
  {
    return values.empty() ? 0.0 : *std::max_element(values.begin(), values.end());
  }
};

double nis(const Measurement & residual, const Jacobian & h, const Covariance & p,
           const MeasurementCovariance & r)
{
  const MeasurementCovariance s = h * p * h.transpose() + r;
  return residual.dot(s.ldlt().solve(residual));
}

void draw_state(
  cv::Mat & image, const State & state, const Model & model, const auto_aim::Armor & armor, int id,
  int armor_count, const auto_aim::Solver & solver, const cv::Scalar & color,
  const std::string & label)
{
  const auto xyz = model.armor_xyz(state, id, armor_count);
  const auto yaw = tools::limit_rad(state[6] + id * 2 * CV_PI / armor_count);
  const auto points = solver.reproject_armor(xyz, yaw, armor.type, armor.name);
  if (points.size() == 4) {
    for (int i = 0; i < 4; ++i) {
      cv::line(image, points[i], points[(i + 1) % 4], color, 2);
    }
    const auto center = (points[0] + points[1] + points[2] + points[3]) * 0.25f;
    cv::drawMarker(image, center, color, cv::MARKER_CROSS, 24, 2);
    cv::putText(image, label, center + cv::Point2f(12, -12), cv::FONT_HERSHEY_SIMPLEX, 0.7, color, 2);
  }
}
}  // namespace

int main(int argc, char ** argv)
{
  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }
  if (!cli.check()) {
    cli.printErrors();
    return 1;
  }

  const std::string input_path = cli.get<std::string>(0);
  const std::string config = cli.get<std::string>("config-path");
  const int start_index = cli.get<int>("start-index");
  const int end_index = cli.get<int>("end-index");
  bool display = parse_bool(cli.get<std::string>("display"));
  const bool shtech_init = parse_bool(cli.get<std::string>("shtech-init"));

  const auto video_path = fmt::format("{}.avi", input_path);
  const auto text_path = fmt::format("{}.txt", input_path);
  cv::VideoCapture video(video_path);
  std::ifstream gimbal_file(text_path);
  if (!video.isOpened() || !gimbal_file) {
    std::cerr << fmt::format("failed to open {} or {}\n", video_path, text_path);
    return 1;
  }

  video.set(cv::CAP_PROP_POS_FRAMES, start_index);
  for (int i = 0; i < start_index; ++i) {
    GimbalSample skipped;
    if (!read_sample(gimbal_file, skipped)) {
      std::cerr << "start-index exceeds gimbal record length\n";
      return 1;
    }
  }

  auto_aim::Solver solver(config);
  auto_aim::YOLO yolo(config, false);
  tools::Exiter exiter;
  tools::Plotter plotter;
  Model model;
  std::optional<auto_aim::Armor> reference;
  std::optional<tools::ExtendedKalmanFilter> ekf;
  std::unique_ptr<tools::IteratedExtendedKalmanFilter> iekf;
  double previous_t = 0;
  double delta_angle = 0;
  int frame = 0;
  int processed_frames = 0;
  int compared_frames = 0;
  int iekf_position_wins = 0;
  int iekf_yaw_wins = 0;
  ErrorSummary ekf_position_errors;
  ErrorSummary iekf_position_errors;
  ErrorSummary ekf_yaw_errors;
  ErrorSummary iekf_yaw_errors;
  ErrorSummary ekf_nis_values;
  ErrorSummary iekf_nis_values;
  ErrorSummary early_ekf_position_errors;
  ErrorSummary early_iekf_position_errors;
  ErrorSummary early_ekf_yaw_errors;
  ErrorSummary early_iekf_yaw_errors;
  ErrorSummary early_iekf_nis_values;
  int ekf_nis_failures = 0;
  int iekf_nis_failures = 0;
  double initialization_time = 0.0;
  bool initialized_time = false;
  double max_iekf_position_error = -1.0;
  int max_iekf_frame = -1;
  double max_iekf_time = 0.0;
  int max_iekf_id = -1;
  double max_iekf_nis = 0.0;
  double max_iekf_state_gap = 0.0;
  cv::Mat image;
  GimbalSample sample;

  if (display) {
    try {
      cv::namedWindow("EKF", cv::WINDOW_NORMAL);
      cv::namedWindow("IEKF", cv::WINDOW_NORMAL);
    } catch (const cv::Exception & e) {
      std::cerr << "display disabled: OpenCV GUI backend is unavailable: " << e.what() << "\n";
      display = false;
    }
  }

  for (int frame_count = start_index; !exiter.exit(); ++frame_count) {
    if (end_index > 0 && frame_count > end_index) break;
    if (!video.read(image) || !read_sample(gimbal_file, sample)) break;
    frame = frame_count;
    ++processed_frames;
    solver.set_R_gimbal2world(sample.q);
    auto armors = yolo.detect(image, frame_count);
    auto selected = armors.end();
    if (reference) {
      selected = std::find_if(armors.begin(), armors.end(), [&](const auto_aim::Armor & a) {
        return a.name == reference->name && a.type == reference->type;
      });
    } else if (!armors.empty()) {
      selected = armors.begin();
    }

    nlohmann::json data;
    data["t"] = sample.t;
    data["frame"] = frame;
    data["measurement_valid"] = 0;
    data["initialized"] = ekf.has_value() ? 1 : 0;

    cv::Mat ekf_view = image.clone();
    cv::Mat iekf_view = image.clone();

    if (selected != armors.end()) {
      solver.solve(*selected);
      if (!reference) {
        reference = *selected;
        const int n = model.armor_num(*selected);
        // SHtech uses P0=I and initializes the center from the first armor.
        // Use the same state and covariance for both filters in this test.
        const auto x0 = model.initial(*selected, shtech_init ? 0.26 : model.radius(*selected), n);
        const auto pdiag = shtech_init ? Eigen::VectorXd::Ones(11) : model.p0(*selected);
        Covariance p0 = pdiag.asDiagonal();
        auto add = model.add();
        auto subtract = model.subtract();
        ekf.emplace(x0, p0, add);
        auto f = [n](const State & x, double dt) {
          State y = x;
          y[0] += dt * x[1]; y[2] += dt * x[3]; y[4] += dt * x[5]; y[6] = tools::limit_rad(x[6] + dt * x[7]);
          return y;
        };
        auto F = [](const State &, double dt) {
          Covariance m = Covariance::Identity();
          m(0, 1) = m(2, 3) = m(4, 5) = m(6, 7) = dt;
          return m;
        };
        const bool is_outpost = selected->name == auto_aim::ArmorName::outpost;
        const double center_yaw = std::atan2(selected->xyz_in_world[1], selected->xyz_in_world[0]);
        delta_angle = tools::limit_rad(selected->ypr_in_world[0] - center_yaw);
        auto Q = [is_outpost, &model](const State &, double dt) {
          return model.process_noise(is_outpost, dt);
        };
        auto h = [n, &model](const State & x, int id) { return model.observe(x, id, n); };
        auto H = [n, &model](const State & x, int id) { return model.h_jacobian(x, id, n); };
        auto R = [&delta_angle, &model](const Measurement & z) {
          return model.measurement_noise(z, delta_angle);
        };
        auto subtract_measurement = [](const Measurement & a, const Measurement & b) {
          Measurement d = a - b;
          d[0] = tools::limit_rad(d[0]);
          d[1] = tools::limit_rad(d[1]);
          d[3] = tools::limit_rad(d[3]);
          return d;
        };
        iekf = std::make_unique<tools::IteratedExtendedKalmanFilter>(
          f, F, h, H, Q, R, subtract_measurement, x0, p0, add, subtract);
        previous_t = sample.t;
        initialization_time = sample.t;
        initialized_time = true;
        data["initialized"] = 1;
        if (display) {
          cv::drawMarker(ekf_view, selected->center, {0, 255, 0}, cv::MARKER_CROSS, 24, 2);
          cv::drawMarker(iekf_view, selected->center, {0, 255, 0}, cv::MARKER_CROSS, 24, 2);
        }
      } else {
        const int n = model.armor_num(*reference);
        const auto ypd = selected->ypd_in_world;
        const Measurement z{ypd[0], ypd[1], ypd[2], selected->ypr_in_world[0]};
        const double dt = std::clamp(sample.t - previous_t, 1e-4, 0.2);
        previous_t = sample.t;
        // The two filters receive exactly the same z, dt, and covariance.
        const State ekf_prediction = ekf->x;
        const State iekf_prediction = iekf->state();
        Covariance F = Covariance::Identity();
        F(0, 1) = dt;
        F(2, 3) = dt;
        F(4, 5) = dt;
        F(6, 7) = dt;
        const bool is_outpost = reference->name == auto_aim::ArmorName::outpost;
        const Covariance Q = model.process_noise(is_outpost, dt);
        const State ep = [&] { State y = ekf->x; y[0] += dt * y[1]; y[2] += dt * y[3]; y[4] += dt * y[5]; y[6] = tools::limit_rad(y[6] + dt * y[7]); ekf->predict(F, Q, [&](const State & v) { return y; }); return y; }();
        const State ip = iekf->predict(dt);
        // Match the armor id once using the same nearest-three rule as SP.
        // Both filters must consume this shared id when comparing filter quality.
        const int id = model.match_id(ep, *selected, n);
        const auto center_yaw = std::atan2(selected->xyz_in_world[1], selected->xyz_in_world[0]);
        // Update the shared R parameter before both filters consume this frame.
        delta_angle = tools::limit_rad(selected->ypr_in_world[0] - center_yaw);
        const auto R = model.measurement_noise(z, delta_angle);
        const auto H_ekf = model.h_jacobian(ekf->x, id, n);
        const auto h_ekf = model.observe(ekf->x, id, n);
        const auto h_iekf = model.observe(ip, id, n);
        Jacobian H_iekf = model.h_jacobian(ip, id, n);
        Measurement ekf_residual = z - h_ekf;
        Measurement iekf_residual = z - h_iekf;
        for (Measurement * residual : {&ekf_residual, &iekf_residual}) {
          (*residual)[0] = tools::limit_rad((*residual)[0]);
          (*residual)[1] = tools::limit_rad((*residual)[1]);
          (*residual)[3] = tools::limit_rad((*residual)[3]);
        }
        const double ekf_nis = nis(ekf_residual, H_ekf, ekf->P, R);
        const double iekf_nis = nis(iekf_residual, H_iekf, iekf->covariance(), R);
        ekf->update(z, H_ekf, R, [&](const State & x) { return model.observe(x, id, n); }, [&](const Eigen::VectorXd & a0, const Eigen::VectorXd & b0) { Eigen::VectorXd d = a0 - b0; d[0] = tools::limit_rad(d[0]); d[1] = tools::limit_rad(d[1]); d[3] = tools::limit_rad(d[3]); return d; });
        const auto xs = iekf->update(z, id);
        const double relative_time = initialized_time ? sample.t - initialization_time : 0.0;
        const bool same_input = (std::abs(dt) >= 1e-4) &&
                                (R - model.measurement_noise(z, delta_angle)).norm() < 1e-12;
        data["same_filter_input"] = same_input ? 1 : 0;
        data["dt"] = dt;
        data["relative_time"] = relative_time;
        data["armor_id"] = id;
        data["ekf_iekf_state_gap"] = (ekf->x - xs).norm();
        data["iekf_iterations"] = iekf->last_iterations();
        data["iekf_last_step_norm"] = iekf->last_step_norm();
        data["iekf_state_finite"] = xs.allFinite() ? 1 : 0;
        data["measurement_valid"] = 1;
        data["measurement_yaw"] = z[0]; data["measurement_pitch"] = z[1]; data["measurement_distance"] = z[2]; data["measurement_armor_yaw"] = z[3];
        data["ekf_x"] = ekf->x[0]; data["ekf_y"] = ekf->x[2]; data["ekf_z"] = ekf->x[4]; data["ekf_yaw"] = ekf->x[6]; data["ekf_vx"] = ekf->x[1]; data["ekf_vy"] = ekf->x[3]; data["ekf_vz"] = ekf->x[5]; data["ekf_vyaw"] = ekf->x[7];
        data["iekf_x"] = xs[0]; data["iekf_y"] = xs[2]; data["iekf_z"] = xs[4]; data["iekf_yaw"] = xs[6]; data["iekf_vx"] = xs[1]; data["iekf_vy"] = xs[3]; data["iekf_vz"] = xs[5]; data["iekf_vyaw"] = xs[7];
        data["ekf_position_residual"] = norm_position(ep, z, model, id, n); data["iekf_position_residual"] = norm_position(ip, z, model, id, n);
        data["ekf_update_position_residual"] = norm_position(ekf->x, z, model, id, n); data["iekf_update_position_residual"] = norm_position(xs, z, model, id, n);
        data["ekf_residual_yaw"] = ekf_residual[0]; data["ekf_residual_pitch"] = ekf_residual[1]; data["ekf_residual_distance"] = ekf_residual[2]; data["ekf_residual_armor_yaw"] = ekf_residual[3];
        data["iekf_residual_yaw"] = iekf_residual[0]; data["iekf_residual_pitch"] = iekf_residual[1]; data["iekf_residual_distance"] = iekf_residual[2]; data["iekf_residual_armor_yaw"] = iekf_residual[3];
        data["ekf_nis"] = ekf_nis; data["iekf_nis"] = iekf_nis;
        data["ekf_nis_consistent"] = ekf_nis <= 9.488 ? 1 : 0;
        data["iekf_nis_consistent"] = iekf_nis <= 9.488 ? 1 : 0;
        data["ekf_one_step_position_error"] = data["ekf_position_residual"];
        data["iekf_one_step_position_error"] = data["iekf_position_residual"];
        data["ekf_one_step_yaw_error"] = ekf_residual[0];
        data["iekf_one_step_yaw_error"] = iekf_residual[0];

        const auto ekf_position_error = norm_position(ep, z, model, id, n);
        const auto iekf_position_error = norm_position(ip, z, model, id, n);
        const auto ekf_yaw_error = std::abs(ekf_residual[0]);
        const auto iekf_yaw_error = std::abs(iekf_residual[0]);
        if (!xs.allFinite()) {
          std::cerr << fmt::format("IEKF became non-finite at frame {}\n", frame_count);
          break;
        }
        ekf_position_errors.add(ekf_position_error);
        iekf_position_errors.add(iekf_position_error);
        ekf_yaw_errors.add(ekf_yaw_error);
        iekf_yaw_errors.add(iekf_yaw_error);
        ekf_nis_values.add(ekf_nis);
        iekf_nis_values.add(iekf_nis);
        if (ekf_nis > 9.488) ++ekf_nis_failures;
        if (iekf_nis > 9.488) ++iekf_nis_failures;
        if (relative_time <= 2.0) {
          early_ekf_position_errors.add(ekf_position_error);
          early_iekf_position_errors.add(iekf_position_error);
          early_ekf_yaw_errors.add(ekf_yaw_error);
          early_iekf_yaw_errors.add(iekf_yaw_error);
          early_iekf_nis_values.add(iekf_nis);
        }
        if (iekf_position_error > max_iekf_position_error) {
          max_iekf_position_error = iekf_position_error;
          max_iekf_frame = frame_count;
          max_iekf_time = relative_time;
          max_iekf_id = id;
          max_iekf_nis = iekf_nis;
          max_iekf_state_gap = (ekf->x - xs).norm();
        }
        ++compared_frames;
        if (iekf_position_error < ekf_position_error) ++iekf_position_wins;
        if (iekf_yaw_error < ekf_yaw_error) ++iekf_yaw_wins;

        if (display) {
          cv::drawMarker(ekf_view, selected->center, {0, 255, 0}, cv::MARKER_CROSS, 24, 2);
          cv::drawMarker(iekf_view, selected->center, {0, 255, 0}, cv::MARKER_CROSS, 24, 2);
          draw_state(ekf_view, ekf->x, model, *selected, id, n, solver, {0, 0, 255}, "EKF");
          draw_state(iekf_view, xs, model, *selected, id, n, solver, {255, 0, 0}, "IEKF");
        }
      }
    }
    if (display) {
      cv::putText(ekf_view, fmt::format("frame {}", frame), {20, 35}, cv::FONT_HERSHEY_SIMPLEX, 0.8, {255, 255, 255}, 2);
      cv::putText(iekf_view, fmt::format("frame {}", frame), {20, 35}, cv::FONT_HERSHEY_SIMPLEX, 0.8, {255, 255, 255}, 2);
      try {
        cv::imshow("EKF", ekf_view);
        cv::imshow("IEKF", iekf_view);
        if (cv::waitKey(1) == 'q') break;
      } catch (const cv::Exception & e) {
        std::cerr << "display disabled: " << e.what() << "\n";
        display = false;
      }
    }
    plotter.plot(data);
    ++frame;
  }
  if (display) cv::destroyAllWindows();
  std::cout << "processed " << processed_frames << " frames\n";
  if (compared_frames > 0) {
    std::cout << fmt::format(
      "compared {} frames\n"
      "one-step position mean: EKF={:.6f} m, IEKF={:.6f} m\n"
      "one-step position RMSE: EKF={:.6f} m, IEKF={:.6f} m\n"
      "one-step position median/P95/max: EKF={:.6f}/{:.6f}/{:.6f} m, IEKF={:.6f}/{:.6f}/{:.6f} m\n"
      "one-step yaw mean: EKF={:.6f} rad, IEKF={:.6f} rad\n"
      "one-step yaw RMSE: EKF={:.6f} rad, IEKF={:.6f} rad\n"
      "one-step yaw median/P95/max: EKF={:.6f}/{:.6f}/{:.6f} rad, IEKF={:.6f}/{:.6f}/{:.6f} rad\n"
      "NIS mean/RMSE/P95: EKF={:.6f}/{:.6f}/{:.6f}, IEKF={:.6f}/{:.6f}/{:.6f}\n"
      "NIS > chi2(4, 95%)=9.488: EKF={} ({:.1f}%), IEKF={} ({:.1f}%)\n"
      "IEKF wins: position={:.1f}%, yaw={:.1f}%\n",
      compared_frames,
      ekf_position_errors.mean(), iekf_position_errors.mean(),
      ekf_position_errors.rmse(), iekf_position_errors.rmse(),
      ekf_position_errors.percentile(0.50), ekf_position_errors.percentile(0.95), ekf_position_errors.max(),
      iekf_position_errors.percentile(0.50), iekf_position_errors.percentile(0.95), iekf_position_errors.max(),
      ekf_yaw_errors.mean(), iekf_yaw_errors.mean(),
      ekf_yaw_errors.rmse(), iekf_yaw_errors.rmse(),
      ekf_yaw_errors.percentile(0.50), ekf_yaw_errors.percentile(0.95), ekf_yaw_errors.max(),
      iekf_yaw_errors.percentile(0.50), iekf_yaw_errors.percentile(0.95), iekf_yaw_errors.max(),
      ekf_nis_values.mean(), ekf_nis_values.rmse(), ekf_nis_values.percentile(0.95),
      iekf_nis_values.mean(), iekf_nis_values.rmse(), iekf_nis_values.percentile(0.95),
      ekf_nis_failures, 100.0 * ekf_nis_failures / compared_frames,
      iekf_nis_failures, 100.0 * iekf_nis_failures / compared_frames,
      100.0 * iekf_position_wins / compared_frames,
      100.0 * iekf_yaw_wins / compared_frames);
    if (!early_iekf_position_errors.values.empty()) {
      std::cout << fmt::format(
        "first 2 s ({} compared frames): position mean/RMSE EKF={:.6f}/{:.6f} m, "
        "IEKF={:.6f}/{:.6f} m; yaw RMSE EKF={:.6f} rad, IEKF={:.6f} rad; "
        "IEKF NIS mean={:.6f}\n",
        early_iekf_position_errors.values.size(), early_ekf_position_errors.mean(),
        early_ekf_position_errors.rmse(), early_iekf_position_errors.mean(),
        early_iekf_position_errors.rmse(), early_ekf_yaw_errors.rmse(),
        early_iekf_yaw_errors.rmse(), early_iekf_nis_values.mean());
    }
    std::cout << fmt::format(
      "largest IEKF one-step position residual: frame={} t={:.3f}s id={} error={:.6f}m "
      "NIS={:.6f} EKF-IEKF state gap={:.6f}\n",
      max_iekf_frame, max_iekf_time, max_iekf_id, max_iekf_position_error, max_iekf_nis,
      max_iekf_state_gap);
  }
  return 0;
}
