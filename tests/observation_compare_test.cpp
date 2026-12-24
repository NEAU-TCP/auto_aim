#include <Eigen/Dense>
#include <fmt/core.h>

#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <list>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include <nlohmann/json.hpp>
#include <yaml-cpp/yaml.h>

#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/target.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/extended_kalman_filter.hpp"
#include "tools/iekf/iesekf.hpp"
#include "tools/exiter.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/uv/uv_observer.hpp"
#include "tools/uvl/uvl_observer.hpp"

const std::string keys =
  "{help h usage ? |                   | 输出命令行参数说明 }"
  "{config-path c  | configs/standard3.yaml | yaml配置文件的路径}"
  "{start-index s  | 0                 | 视频起始帧下标    }"
  "{end-index e    | 0                 | 视频结束帧下标    }"
  "{display d      | true              | 是否显示观测对比画面}"
  "{@input-path    | records/move/move | avi和txt文件的路径}";

namespace
{
struct GimbalSample
{
  double t;
  Eigen::Quaterniond q;
};

struct Summary
{
  int valid = 0;
  int jumps = 0;
  double total_ms = 0.0;
  double total_error = 0.0;

  void add(bool is_valid, double error, double jump, double elapsed_ms, double jump_threshold)
  {
    if (is_valid) {
      ++valid;
      if (std::isfinite(error)) total_error += error;
    }
    total_ms += elapsed_ms;
    if (std::isfinite(jump) && jump > jump_threshold) ++jumps;
  }
};

bool read_sample(std::ifstream & file, GimbalSample & sample)
{
  double w, x, y, z;
  if (!(file >> sample.t >> w >> x >> y >> z)) return false;
  sample.q = Eigen::Quaterniond(w, x, y, z);
  return true;
}

bool parse_bool(const std::string & value)
{
  return value == "true" || value == "True" || value == "TRUE" || value == "1";
}

std::array<cv::Point2f, 4> armor_points(const auto_aim::Armor & armor)
{
  std::array<cv::Point2f, 4> points{};
  if (armor.points.size() == points.size()) {
    std::copy(armor.points.begin(), armor.points.end(), points.begin());
  }
  return points;
}

double point_error(const std::array<cv::Point2f, 4> & a, const auto_aim::Armor & armor)
{
  double error = 0.0;
  for (int i = 0; i < 4; ++i) error += cv::norm(a[i] - armor.points[i]);
  return error / 4.0;
}

template<typename T>
double average_ms(const T & summary, int count)
{
  return count == 0 ? 0.0 : summary.total_ms / count;
}

template<typename T>
double average_error(const T & summary, int count)
{
  return count == 0 ? 0.0 : summary.total_error / count;
}

struct PoseFit
{
  cv::Vec3d rvec;
  cv::Vec3d tvec;
  bool valid = false;
};

std::chrono::steady_clock::time_point record_time(double seconds)
{
  return std::chrono::steady_clock::time_point{} +
         std::chrono::duration_cast<std::chrono::steady_clock::duration>(
           std::chrono::duration<double>(seconds));
}

auto_aim::Target make_sp_target(
  const auto_aim::Armor & armor, std::chrono::steady_clock::time_point timestamp)
{
  double radius;
  int armor_num;
  Eigen::VectorXd p0;
  const bool balance = armor.type == auto_aim::ArmorType::big &&
                       (armor.name == auto_aim::ArmorName::three ||
                        armor.name == auto_aim::ArmorName::four ||
                        armor.name == auto_aim::ArmorName::five);
  if (balance) {
    radius = 0.2;
    armor_num = 2;
    p0 = Eigen::VectorXd{{1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1}};
  } else if (armor.name == auto_aim::ArmorName::outpost) {
    radius = 0.2765;
    armor_num = 3;
    p0 = Eigen::VectorXd{{1, 64, 1, 64, 1, 81, 0.4, 100, 1e-4, 0, 0}};
  } else if (armor.name == auto_aim::ArmorName::base) {
    radius = 0.3205;
    armor_num = 3;
    p0 = Eigen::VectorXd{{1, 64, 1, 64, 1, 64, 0.4, 100, 1e-4, 0, 0}};
  } else {
    radius = 0.2;
    armor_num = 4;
    p0 = Eigen::VectorXd{{1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1}};
  }
  return auto_aim::Target(armor, timestamp, radius, armor_num, p0);
}

auto_aim::Armor armor_from_pose(
  const auto_aim::Armor & source, const PoseFit & pose,
  const Eigen::Matrix3d & camera_to_gimbal, const Eigen::Vector3d & camera_to_gimbal_translation,
  const Eigen::Matrix3d & gimbal_to_world)
{
  auto armor = source;
  cv::Mat rotation_cv;
  cv::Rodrigues(pose.rvec, rotation_cv);
  Eigen::Matrix3d armor_to_camera;
  cv::cv2eigen(rotation_cv, armor_to_camera);
  const Eigen::Vector3d camera_xyz(pose.tvec[0], pose.tvec[1], pose.tvec[2]);
  armor.xyz_in_gimbal = camera_to_gimbal * camera_xyz + camera_to_gimbal_translation;
  armor.xyz_in_world = gimbal_to_world * armor.xyz_in_gimbal;
  const auto armor_to_gimbal = camera_to_gimbal * armor_to_camera;
  const auto armor_to_world = gimbal_to_world * armor_to_gimbal;
  armor.ypr_in_gimbal = tools::eulers(armor_to_gimbal, 2, 1, 0);
  armor.ypr_in_world = tools::eulers(armor_to_world, 2, 1, 0);
  armor.ypd_in_world = tools::xyz2ypd(armor.xyz_in_world);
  return armor;
}

enum class FeatureModel { uv, uvl };

int target_armor_count(auto_aim::ArmorType type, auto_aim::ArmorName name)
{
  if (type == auto_aim::ArmorType::big &&
      (name == auto_aim::ArmorName::three || name == auto_aim::ArmorName::four ||
       name == auto_aim::ArmorName::five))
    return 2;
  if (name == auto_aim::ArmorName::outpost || name == auto_aim::ArmorName::base) return 3;
  return 4;
}

Eigen::Matrix<double, 8, 1> feature_difference(
  const Eigen::Matrix<double, 8, 1> & a, const Eigen::Matrix<double, 8, 1> & b,
  FeatureModel model)
{
  Eigen::Matrix<double, 8, 1> difference = a - b;
  if (model == FeatureModel::uvl) {
    difference[0] = tools::limit_rad(difference[0]);
    difference[4] = tools::limit_rad(difference[4]);
  }
  return difference;
}

std::array<cv::Point2f, 4> uv_to_points(const Eigen::Matrix<double, 8, 1> & observation)
{
  return {cv::Point2f(observation[0], observation[1]),
          cv::Point2f(observation[4], observation[5]),
          cv::Point2f(observation[6], observation[7]),
          cv::Point2f(observation[2], observation[3])};
}

std::array<cv::Point2f, 4> uvl_to_points(const Eigen::Matrix<double, 8, 1> & observation)
{
  std::array<cv::Point2f, 4> points{};
  for (int bar = 0; bar < 2; ++bar) {
    const int i = bar * 4;
    const double dx = std::sin(observation[i]) * observation[i + 3] * 0.5;
    const double dy = std::cos(observation[i]) * observation[i + 3] * 0.5;
    const cv::Point2f top(
      static_cast<float>(observation[i + 1] + dx),
      static_cast<float>(observation[i + 2] + dy));
    const cv::Point2f bottom(
      static_cast<float>(observation[i + 1] - dx),
      static_cast<float>(observation[i + 2] - dy));
    if (bar == 0) {
      points[0] = top;
      points[3] = bottom;
    } else {
      points[1] = top;
      points[2] = bottom;
    }
  }
  return points;
}

double point_rmse(
  const std::array<cv::Point2f, 4> & predicted,
  const std::array<cv::Point2f, 4> & measured)
{
  double squared_error = 0.0;
  for (int i = 0; i < 4; ++i) squared_error += cv::norm(predicted[i] - measured[i]) * cv::norm(predicted[i] - measured[i]);
  return std::sqrt(squared_error / 4.0);
}

struct ErrorStats
{
  std::vector<double> values;

  void add(double value)
  {
    if (std::isfinite(value)) values.push_back(value);
  }

  double mean() const
  {
    if (values.empty()) return 0.0;
    double sum = 0.0;
    for (double value : values) sum += value;
    return sum / values.size();
  }

  double rmse() const
  {
    if (values.empty()) return 0.0;
    double sum = 0.0;
    for (double value : values) sum += value * value;
    return std::sqrt(sum / values.size());
  }

  double percentile(double p) const
  {
    if (values.empty()) return 0.0;
    auto sorted = values;
    std::sort(sorted.begin(), sorted.end());
    const auto index = static_cast<std::size_t>(std::ceil(p * sorted.size())) - 1;
    return sorted[std::min(index, sorted.size() - 1)];
  }

  double max() const { return values.empty() ? 0.0 : *std::max_element(values.begin(), values.end()); }
};

std::vector<cv::Point3f> armor_model_points(auto_aim::ArmorType type)
{
  const float half_width = type == auto_aim::ArmorType::big ? 0.115f : 0.0675f;
  constexpr float half_height = 0.028f;
  return {{0, half_width, half_height}, {0, -half_width, half_height},
          {0, -half_width, -half_height}, {0, half_width, -half_height}};
}

class DirectFeatureEkf
{
public:
  using State = Eigen::VectorXd;
  using Observation = Eigen::Matrix<double, 8, 1>;

  DirectFeatureEkf(
    const auto_aim::Target & seed, FeatureModel model, auto_aim::ArmorType type,
    auto_aim::ArmorName name, const cv::Mat & camera_matrix, const cv::Mat & distortion,
    const Eigen::Matrix3d & camera_to_gimbal,
    const Eigen::Vector3d & camera_to_gimbal_translation)
  : model_(model), type_(type), name_(name), armor_count_(target_armor_count(type, name)),
    camera_matrix_(camera_matrix.clone()),
    distortion_(distortion.clone()), camera_to_gimbal_(camera_to_gimbal),
    camera_to_gimbal_translation_(camera_to_gimbal_translation)
  {
    auto x_add = [](const State & a, const State & b) {
      State result = a + b;
      result[6] = tools::limit_rad(result[6]);
      return result;
    };
    State initial = seed.ekf_x();
    Eigen::MatrixXd covariance = seed.ekf().P;
    if (model_ == FeatureModel::uv) {
      // RMCS RobotModel::Context::reset_covariance(), reordered to SP's state.
      covariance.setZero();
      covariance.diagonal() << 64.0, 64.0, 64.0, 64.0, 64.0, 64.0,
        0.4, 100.0, 1e-2, 1e-2, 1e-2;
    } else {
      // Awakening ArmorTarget::reset(): position/velocity, rotation and geometry priors.
      covariance.setZero();
      covariance.diagonal() << 1.0, 10.0, 1.0, 10.0, 1.0, 10.0,
        1.0, 100.0, 1.0, 1.0, 1.0;
    }
    ekf_ = tools::ExtendedKalmanFilter(initial, covariance, x_add);
  }

  void predict(double dt, auto_aim::ArmorName target_name)
  {
    Eigen::MatrixXd F = Eigen::MatrixXd::Identity(11, 11);
    F(0, 1) = dt;
    F(2, 3) = dt;
    F(4, 5) = dt;
    F(6, 7) = dt;
    const double v1 = model_ == FeatureModel::uv
                        ? (target_name == auto_aim::ArmorName::outpost ? 1e-8 : 0.2)
                        : (target_name == auto_aim::ArmorName::outpost ? 10.0 : 30.0);
    const double v2 = model_ == FeatureModel::uv
                        ? (target_name == auto_aim::ArmorName::outpost ? 1e-8 : 1.0)
                        : (target_name == auto_aim::ArmorName::outpost ? 0.01 : 30.0);
    const double a = dt * dt * dt * dt / 4.0;
    const double b = dt * dt * dt / 2.0;
    const double c = dt * dt;
    Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(11, 11);
    if (model_ == FeatureModel::uv) {
      // RMCS stores these entries directly as process-noise variances.
      Q.diagonal() << 1e-4, 0.2, 1e-4, 0.2, 1e-8, 1e-8,
        1e-3, 1.0, 1e-8, 1e-8, 1e-8;
      ekf_.predict(F, Q, [&](const State & state) {
        State result = F * state;
        result[6] = tools::limit_rad(result[6]);
        return result;
      });
      return;
    }
    for (const int offset : {0, 2, 4}) {
      Q(offset, offset) = a * v1;
      Q(offset, offset + 1) = b * v1;
      Q(offset + 1, offset) = b * v1;
      Q(offset + 1, offset + 1) = c * v1;
    }
    Q(6, 6) = a * v2;
    Q(6, 7) = b * v2;
    Q(7, 6) = b * v2;
    Q(7, 7) = c * v2;
    if (model_ == FeatureModel::uvl) {
      Q(8, 8) = 1e-7;
      Q(9, 9) = 1e-7;
      Q(10, 10) = 1e-7;
    }
    ekf_.predict(F, Q, [&](const State & state) {
      State result = F * state;
      result[6] = tools::limit_rad(result[6]);
      return result;
    });
  }

  void update(
    const Observation & measured, const Eigen::Matrix3d & gimbal_to_world,
    double lightbar_length_px, int armor_id)
  {
    const auto h = [&](const State & state) { return observe(state, gimbal_to_world, armor_id); };
    const Observation predicted = h(ekf_.x);
    last_residual_norm_ = feature_difference(measured, predicted, model_).norm();
    Eigen::Matrix<double, 8, 11> H;
    constexpr double epsilon = 1e-5;
    for (int column = 0; column < 11; ++column) {
      State perturbed = ekf_.x;
      perturbed[column] += epsilon;
      H.col(column) = feature_difference(h(perturbed), predicted, model_) / epsilon;
    }

    Eigen::Matrix<double, 8, 8> R = Eigen::Matrix<double, 8, 8>::Zero();
    if (model_ == FeatureModel::uv) {
      // RMCS RobotModel::Config::noise_observation (endpoint pixels).
      R.diagonal().setConstant(40.0 * 40.0);
    } else {
      // Awakening ArmorTrackerCfg::u_r: length-scaled UVL covariance.
      const double length = std::max(1.0, lightbar_length_px);
      for (int bar = 0; bar < 2; ++bar) {
        const int i = bar * 4;
        R(i, i) = 0.1 * 0.1 / 2.0;
        R(i + 1, i + 1) = (0.2 * length) * (0.2 * length) / 2.0;
        R(i + 2, i + 2) = (0.2 * length) * (0.2 * length) / 2.0;
        R(i + 3, i + 3) = (0.5 * length) * (0.5 * length) / 2.0;
      }
    }
    auto subtract = [&](const Eigen::VectorXd & a, const Eigen::VectorXd & b) {
      Eigen::VectorXd residual = a - b;
      if (model_ == FeatureModel::uvl) {
        residual[0] = tools::limit_rad(residual[0]);
        residual[4] = tools::limit_rad(residual[4]);
      }
      return residual;
    };
    ekf_.update(measured, H, R, h, subtract);
  }

  const State & state() const { return ekf_.x; }
  const tools::ExtendedKalmanFilter & filter() const { return ekf_; }
  double residual_norm() const { return last_residual_norm_; }

public:
  Observation observe_state(
    const State & state, const Eigen::Matrix3d & gimbal_to_world, int armor_id = 0) const
  {
    return observe(state, gimbal_to_world, armor_id);
  }

private:
  Observation observe(
    const State & state, const Eigen::Matrix3d & gimbal_to_world, int armor_id) const
  {
    const double pitch = name_ == auto_aim::ArmorName::outpost ? -15.0 * CV_PI / 180.0 :
                                                                  15.0 * CV_PI / 180.0;
    const double yaw = tools::limit_rad(state[6] + armor_id * 2.0 * CV_PI / armor_count_);
    const bool use_l_h = armor_count_ == 4 && (armor_id == 1 || armor_id == 3);
    const double radius = use_l_h ? state[8] + state[9] : state[8];
    const Eigen::Vector3d center_world{
      state[0] - radius * std::cos(yaw), state[2] - radius * std::sin(yaw),
      state[4] + (use_l_h ? state[10] : 0.0)};
    const double sy = std::sin(yaw), cy = std::cos(yaw);
    const double sp = std::sin(pitch), cp = std::cos(pitch);
    Eigen::Matrix3d armor_to_world{
      {cy * cp, -sy, cy * sp}, {sy * cp, cy, sy * sp}, {-sp, 0.0, cp}};
    const Eigen::Matrix3d world_to_camera =
      camera_to_gimbal_.transpose() * gimbal_to_world.transpose();
    const Eigen::Vector3d world_to_camera_translation =
      -camera_to_gimbal_.transpose() * camera_to_gimbal_translation_;
    cv::Mat rotation_cv;
    cv::Mat translation_cv;
    const Eigen::Matrix3d armor_to_camera = (world_to_camera * armor_to_world).eval();
    cv::eigen2cv(armor_to_camera, rotation_cv);
    cv::Rodrigues(rotation_cv, rotation_cv);
    const Eigen::Vector3d camera_translation =
      world_to_camera * center_world + world_to_camera_translation;
    translation_cv = (cv::Mat_<double>(3, 1) << camera_translation.x(), camera_translation.y(),
                     camera_translation.z());
    std::vector<cv::Point2f> projected;
    cv::projectPoints(
      armor_model_points(type_), rotation_cv, translation_cv, camera_matrix_, distortion_, projected);
    std::array<cv::Point2f, 4> points{};
    if (projected.size() == points.size()) std::copy(projected.begin(), projected.end(), points.begin());
    return model_ == FeatureModel::uv ? tools::uv::from_lightbar_points(points) :
                                        tools::uvl::from_lightbar_points(points);
  }

  FeatureModel model_;
  auto_aim::ArmorType type_;
  auto_aim::ArmorName name_;
  int armor_count_;
  cv::Mat camera_matrix_;
  cv::Mat distortion_;
  Eigen::Matrix3d camera_to_gimbal_;
  Eigen::Vector3d camera_to_gimbal_translation_;
  tools::ExtendedKalmanFilter ekf_;
  double last_residual_norm_ = 0.0;
};

class DirectUvlIekf
{
public:
  using State = Eigen::VectorXd;
  using Observation = Eigen::Matrix<double, 8, 1>;

  DirectUvlIekf(
    const auto_aim::Target & seed, auto_aim::ArmorType type, auto_aim::ArmorName name,
    const cv::Mat & camera_matrix, const cv::Mat & distortion,
    const Eigen::Matrix3d & camera_to_gimbal,
    const Eigen::Vector3d & camera_to_gimbal_translation)
  : helper_(seed, FeatureModel::uvl, type, name, camera_matrix, distortion, camera_to_gimbal,
            camera_to_gimbal_translation), name_(name), gimbal_to_world_(Eigen::Matrix3d::Identity())
  {
    auto transition = [](const State & x, double dt) {
      State result = x;
      result[0] += dt * x[1];
      result[2] += dt * x[3];
      result[4] += dt * x[5];
      result[6] = tools::limit_rad(x[6] + dt * x[7]);
      return result;
    };
    auto jacobian = [](const State &, double dt) {
      Eigen::MatrixXd f = Eigen::MatrixXd::Identity(11, 11);
      f(0, 1) = dt; f(2, 3) = dt; f(4, 5) = dt; f(6, 7) = dt;
      return f;
    };
    auto process_noise = [this](const State &, double dt) {
      const double v1 = name_ == auto_aim::ArmorName::outpost ? 10.0 : 100.0;
      const double v2 = name_ == auto_aim::ArmorName::outpost ? 0.1 : 400.0;
      const double a = dt * dt * dt * dt / 4.0;
      const double b = dt * dt * dt / 2.0;
      const double c = dt * dt;
      Eigen::MatrixXd q = Eigen::MatrixXd::Zero(11, 11);
      for (const int offset : {0, 2, 4}) {
        q(offset, offset) = a * v1; q(offset, offset + 1) = b * v1;
        q(offset + 1, offset) = b * v1; q(offset + 1, offset + 1) = c * v1;
      }
      q(6, 6) = a * v2; q(6, 7) = b * v2;
      q(7, 6) = b * v2; q(7, 7) = c * v2;
      return q;
    };
    auto observation = [this](const State & x, int id) {
      return helper_.observe_state(x, gimbal_to_world_, id);
    };
    auto observation_jacobian = [this](const State & x, int id) {
      constexpr double epsilon = 1e-5;
      Eigen::Matrix<double, 8, 11> h;
      const auto base = helper_.observe_state(x, gimbal_to_world_, id);
      for (int column = 0; column < 11; ++column) {
        State perturbed = x;
        perturbed[column] += epsilon;
        h.col(column) =
          feature_difference(helper_.observe_state(perturbed, gimbal_to_world_, id), base,
                             FeatureModel::uvl) /
          epsilon;
      }
      return h;
    };
    auto measurement_noise = [](const Observation & z) {
      Eigen::Matrix<double, 8, 8> r = Eigen::Matrix<double, 8, 8>::Zero();
      for (int bar = 0; bar < 2; ++bar) {
        const int i = bar * 4;
        const double length = std::max(1.0, z[i + 3]);
        r(i, i) = 0.1 * 0.1;
        r(i + 1, i + 1) = (0.2 * length) * (0.2 * length);
        r(i + 2, i + 2) = (0.2 * length) * (0.2 * length);
        r(i + 3, i + 3) = (0.5 * length) * (0.5 * length);
      }
      return r;
    };
    auto subtract = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) {
      Eigen::VectorXd result = a - b;
      result[0] = tools::limit_rad(result[0]);
      result[4] = tools::limit_rad(result[4]);
      return result;
    };
    auto state_add = [](const State & a, const State & b) {
      State result = a + b;
      result[6] = tools::limit_rad(result[6]);
      return result;
    };
    auto state_subtract = [](const State & a, const State & b) { return a - b; };
    iekf_.emplace(
      transition, jacobian, observation, observation_jacobian, process_noise, measurement_noise,
      subtract, seed.ekf_x(), seed.ekf().P, state_add, state_subtract, 5, 1e-4);
  }

  void predict(double dt, const Eigen::Matrix3d & gimbal_to_world)
  {
    gimbal_to_world_ = gimbal_to_world;
    iekf_->predict(dt);
  }

  void update(const Observation & z, const Eigen::Matrix3d & gimbal_to_world, int armor_id)
  {
    gimbal_to_world_ = gimbal_to_world;
    const auto predicted = helper_.observe_state(iekf_->state(), gimbal_to_world_, armor_id);
    last_residual_norm_ = feature_difference(z, predicted, FeatureModel::uvl).norm();
    iekf_->update(z, armor_id);
  }

  const State & state() const { return iekf_->state(); }
  Observation observe_state(
    const State & state, const Eigen::Matrix3d & gimbal_to_world, int armor_id = 0)
  {
    gimbal_to_world_ = gimbal_to_world;
    return helper_.observe_state(state, gimbal_to_world_, armor_id);
  }
  int iterations() const { return iekf_->last_iterations(); }
  double step_norm() const { return iekf_->last_step_norm(); }
  double residual_norm() const { return last_residual_norm_; }

private:
  DirectFeatureEkf helper_;
  auto_aim::ArmorName name_;
  Eigen::Matrix3d gimbal_to_world_;
  std::optional<tools::IteratedExtendedKalmanFilter> iekf_;
  double last_residual_norm_ = 0.0;
};

// Awakening-style UVL filter kept strictly in this comparison executable.
// Its state is [cx, vcx, cy, vcy, cz, vcz, rot_z, vyaw, log_r1, log_r2, h, rot_y, rot_x].
class AwakeningUvlFilter
{
public:
  using State = Eigen::VectorXd;
  using Observation = Eigen::Matrix<double, 8, 1>;

  AwakeningUvlFilter(
    const auto_aim::Target & seed, auto_aim::ArmorType type, auto_aim::ArmorName name,
    const cv::Mat & camera_matrix, const cv::Mat & distortion,
    const Eigen::Matrix3d & camera_to_gimbal,
    const Eigen::Vector3d & camera_to_gimbal_translation)
  : type_(type), name_(name), armor_count_(target_armor_count(type, name)),
    camera_matrix_(camera_matrix.clone()), distortion_(distortion.clone()),
    camera_to_gimbal_(camera_to_gimbal), camera_to_gimbal_translation_(camera_to_gimbal_translation)
  {
    State initial = State::Zero(13);
    const auto & s = seed.ekf_x();
    initial << s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
      std::log(std::max(0.05, s[8])), std::log(std::max(0.05, s[8] + s[9])), s[10], 0.0, 0.0;
    Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(13, 13);
    covariance.diagonal() << 1.0, 10.0, 1.0, 10.0, 1.0, 10.0, 1.0, 100.0,
      1.0, 1.0, 1.0, 1.0, 1.0;
    auto add = [](const State & a, const State & b) {
      State result = a + b;
      const Eigen::Vector3d nominal_rot(a[12], a[11], a[6]);
      const Eigen::Vector3d delta_rot(b[12], b[11], b[6]);
      const double nominal_norm = nominal_rot.norm();
      const double delta_norm = delta_rot.norm();
      const Eigen::Matrix3d nominal_r = nominal_norm > 1e-12
        ? Eigen::AngleAxisd(nominal_norm, nominal_rot / nominal_norm).toRotationMatrix()
        : Eigen::Matrix3d::Identity();
      const Eigen::Matrix3d delta_r = delta_norm > 1e-12
        ? Eigen::AngleAxisd(delta_norm, delta_rot / delta_norm).toRotationMatrix()
        : Eigen::Matrix3d::Identity();
      const Eigen::Matrix3d next_r = nominal_r * delta_r;
      const Eigen::AngleAxisd next_aa(next_r);
      Eigen::Vector3d next_rot = Eigen::Vector3d::Zero();
      if (next_aa.angle() >= 1e-12) next_rot = next_aa.angle() * next_aa.axis();
      result[6] = tools::limit_rad(next_rot.z()); result[11] = next_rot.y(); result[12] = next_rot.x();
      return result;
    };
    auto subtract = [](const State & a, const State & b) {
      State result = a - b;
      const Eigen::Vector3d ar(a[12], a[11], a[6]);
      const Eigen::Vector3d br(b[12], b[11], b[6]);
      const double an = ar.norm(), bn = br.norm();
      const Eigen::Matrix3d ar_m = an > 1e-12 ? Eigen::AngleAxisd(an, ar / an).toRotationMatrix() : Eigen::Matrix3d::Identity();
      const Eigen::Matrix3d br_m = bn > 1e-12 ? Eigen::AngleAxisd(bn, br / bn).toRotationMatrix() : Eigen::Matrix3d::Identity();
      const Eigen::AngleAxisd aa(br_m.transpose() * ar_m);
      Eigen::Vector3d dr = Eigen::Vector3d::Zero();
      if (aa.angle() >= 1e-12) dr = aa.angle() * aa.axis();
      result[6] = tools::limit_rad(dr.z()); result[11] = dr.y(); result[12] = dr.x();
      return result;
    };
    auto transition = [](const State & x, double dt) {
      State result = x;
      result[0] += x[1] * dt; result[2] += x[3] * dt; result[4] += x[5] * dt;
      Eigen::Vector3d rv(x[12], x[11], x[6]);
      const double norm = rv.norm();
      Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
      if (norm > 1e-12) rotation = Eigen::AngleAxisd(norm, rv / norm).toRotationMatrix();
      rotation = rotation * Eigen::AngleAxisd(x[7] * dt, Eigen::Vector3d::UnitZ()).toRotationMatrix();
      Eigen::AngleAxisd aa(rotation);
      Eigen::Vector3d next = Eigen::Vector3d::Zero();
      if (aa.angle() >= 1e-12) next = aa.angle() * aa.axis();
      result[6] = tools::limit_rad(next.z()); result[11] = next.y(); result[12] = next.x();
      result[8] = std::clamp(result[8], std::log(0.05), std::log(1.0));
      result[9] = std::clamp(result[9], std::log(0.05), std::log(1.0));
      result[10] = std::clamp(result[10], -0.5, 0.5);
      if (std::abs(result[7]) > 20.0) result[7] = 0.0;
      return result;
    };
    auto jacobian = [](const State &, double dt) {
      Eigen::MatrixXd f = Eigen::MatrixXd::Identity(13, 13);
      f(0, 1) = dt; f(2, 3) = dt; f(4, 5) = dt; f(6, 7) = dt;
      return f;
    };
    auto process_noise = [this](const State & x, double dt) {
      Eigen::MatrixXd q = Eigen::MatrixXd::Zero(13, 13);
      const double dt2 = dt * dt, dt3 = dt2 * dt, dt4 = dt2 * dt2;
      const Eigen::Vector3d q_body(30.0, 30.0, 1.0);
      Eigen::Vector3d rv(x[12], x[11], x[6]);
      const double norm = rv.norm();
      const Eigen::Matrix3d car_r = norm > 1e-12
        ? Eigen::AngleAxisd(norm, rv / norm).toRotationMatrix() : Eigen::Matrix3d::Identity();
      const Eigen::Matrix3d q_acc = car_r * q_body.asDiagonal() * car_r.transpose();
      const int p[3] = {0, 2, 4}; const int v[3] = {1, 3, 5};
      for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        q(p[i], p[j]) = 0.25 * dt4 * q_acc(i, j);
        q(p[i], v[j]) = 0.5 * dt3 * q_acc(i, j);
        q(v[i], p[j]) = 0.5 * dt3 * q_acc(i, j);
        q(v[i], v[j]) = dt2 * q_acc(i, j);
      }
      const double qyaw = name_ == auto_aim::ArmorName::outpost ? 0.01 : 30.0;
      q(6, 6) += 0.25 * dt4 * qyaw; q(6, 7) += 0.5 * dt3 * qyaw;
      q(7, 6) += 0.5 * dt3 * qyaw; q(7, 7) += dt2 * qyaw;
      q(8, 8) = 1e-7 / std::pow(std::exp(x[8]), 2);
      q(9, 9) = 1e-7 / std::pow(std::exp(x[9]), 2);
      q(10, 10) = 1e-7; q(11, 11) = 0.1 * dt; q(12, 12) = 0.1 * dt;
      return q;
    };
    auto observation = [this](const State & x, int id) { return observe(x, gimbal_to_world_, id); };
    auto observation_jacobian = [this, add](const State & x, int id) {
      constexpr double eps = 1e-5;
      Eigen::Matrix<double, 8, 13> h;
      const auto base = observe(x, gimbal_to_world_, id);
      for (int i = 0; i < 13; ++i) {
        State perturbation = State::Zero(13); perturbation[i] = eps;
        State p = add(x, perturbation);
        h.col(i) = feature_difference(observe(p, gimbal_to_world_, id), base, FeatureModel::uvl) / eps;
      }
      return h;
    };
    auto measurement_noise = [](const Observation & z) {
      Eigen::Matrix<double, 8, 8> r = Eigen::Matrix<double, 8, 8>::Zero();
      for (int bar = 0; bar < 2; ++bar) {
        const int i = bar * 4; const double length = std::max(1.0, z[i + 3]);
        r(i, i) = 0.1 * 0.1 / 2.0;
        r(i + 1, i + 1) = r(i + 2, i + 2) = std::pow(0.2 * length, 2) / 2.0;
        r(i + 3, i + 3) = std::pow(0.5 * length, 2) / 2.0;
      }
      return r;
    };
    auto z_subtract = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) {
      Eigen::VectorXd r = a - b; r[0] = tools::limit_rad(r[0]); r[4] = tools::limit_rad(r[4]); return r;
    };
    filter_.emplace(transition, jacobian, observation, observation_jacobian, process_noise,
                    measurement_noise, z_subtract, initial, covariance, add, subtract, 5, 1e-4);
  }

  void predict(double dt, const Eigen::Matrix3d & gimbal_to_world) { gimbal_to_world_ = gimbal_to_world; filter_->predict(dt); }
  void update(const Observation & z, const Eigen::Matrix3d & gimbal_to_world, int id) {
    gimbal_to_world_ = gimbal_to_world;
    last_residual_norm_ = feature_difference(z, observe(filter_->state(), gimbal_to_world_, id), FeatureModel::uvl).norm();
    // Awakening performs association gating before feeding an observation to ESEKF.
    // Keep the same protection in this offline comparison when only one armor is available.
    if (std::isfinite(last_residual_norm_) && last_residual_norm_ < 200.0) filter_->update(z, id);
  }
  const State & state() const { return filter_->state(); }
  Observation observe_state(const Eigen::VectorXd & input, const Eigen::Matrix3d & gimbal_to_world, int id = 0) {
    State state = to_state(input);
    return observe(state, gimbal_to_world, id);
  }
  int iterations() const { return filter_->last_iterations(); }
  double step_norm() const { return filter_->last_step_norm(); }
  double residual_norm() const { return last_residual_norm_; }
  Eigen::Vector3d armor_center(int id = 0) const {
    const auto & x = filter_->state();
    const double yaw = x[6] + id * 2.0 * CV_PI / armor_count_;
    const bool lateral = armor_count_ == 4 && (id == 1 || id == 3);
    const double radius = std::exp(lateral ? x[9] : x[8]);
    return Eigen::Vector3d(
      x[0] - radius * std::cos(yaw), x[2] - radius * std::sin(yaw),
      x[4] + (lateral ? x[10] : 0.0));
  }
  double yaw() const {
    const auto & x = filter_->state();
    const Eigen::Vector3d rotation_vector(x[12], x[11], x[6]);
    const double norm = rotation_vector.norm();
    const Eigen::Matrix3d rotation = norm > 1e-12
      ? Eigen::AngleAxisd(norm, rotation_vector / norm).toRotationMatrix()
      : Eigen::Matrix3d::Identity();
    return tools::limit_rad(std::atan2(rotation(1, 0), rotation(0, 0)));
  }

private:
  static State to_state(const Eigen::VectorXd & input) {
    if (input.size() == 13) return input;
    State state = State::Zero(13);
    state << input[0], input[1], input[2], input[3], input[4], input[5], input[6], input[7],
      std::log(std::max(0.05, input[8])), std::log(std::max(0.05, input[8] + input[9])),
      input[10], 0.0, 0.0;
    return state;
  }

  Observation observe(const State & x, const Eigen::Matrix3d & gimbal_to_world, int id) const {
    const double pitch = name_ == auto_aim::ArmorName::outpost ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;
    const double armor_yaw = id * 2.0 * CV_PI / armor_count_;
    const double radius = ((armor_count_ == 4) && (id == 1 || id == 3)) ? std::exp(x[9]) : std::exp(x[8]);
    const double h = ((armor_count_ == 4) && (id == 1 || id == 3)) ? x[10] : 0.0;
    Eigen::Vector3d rv(x[12], x[11], x[6]);
    const double norm = rv.norm();
    const Eigen::Matrix3d car_r = norm > 1e-12 ? Eigen::AngleAxisd(norm, rv / norm).toRotationMatrix() : Eigen::Matrix3d::Identity();
    const Eigen::Matrix3d armor_r = car_r * Eigen::AngleAxisd(armor_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() * Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Vector3d center{x[0], x[2], x[4]};
    const Eigen::Vector3d armor_center = center + car_r * Eigen::Vector3d(-radius * std::cos(armor_yaw), -radius * std::sin(armor_yaw), h);
    const Eigen::Matrix3d world_to_camera = camera_to_gimbal_.transpose() * gimbal_to_world.transpose();
    const Eigen::Vector3d translation = world_to_camera * armor_center - camera_to_gimbal_.transpose() * camera_to_gimbal_translation_;
    cv::Mat rcv, tcv;
    const Eigen::Matrix3d armor_to_camera = (world_to_camera * armor_r).eval();
    cv::eigen2cv(armor_to_camera, rcv); cv::Rodrigues(rcv, rcv);
    tcv = (cv::Mat_<double>(3, 1) << translation.x(), translation.y(), translation.z());
    std::vector<cv::Point2f> projected;
    cv::projectPoints(armor_model_points(type_), rcv, tcv, camera_matrix_, distortion_, projected);
    std::array<cv::Point2f, 4> points{}; std::copy(projected.begin(), projected.end(), points.begin());
    return tools::uvl::from_lightbar_points(points);
  }

  auto_aim::ArmorType type_; auto_aim::ArmorName name_; int armor_count_;
  cv::Mat camera_matrix_, distortion_; Eigen::Matrix3d camera_to_gimbal_;
  Eigen::Vector3d camera_to_gimbal_translation_; Eigen::Matrix3d gimbal_to_world_ = Eigen::Matrix3d::Identity();
  std::optional<tools::IteratedExtendedKalmanFilter> filter_; double last_residual_norm_ = 0.0;
};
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

  const auto input_path = cli.get<std::string>(0);
  const auto config = cli.get<std::string>("config-path");
  const int start_index = cli.get<int>("start-index");
  const int end_index = cli.get<int>("end-index");
  bool display = parse_bool(cli.get<std::string>("display"));

  cv::VideoCapture video(fmt::format("{}.avi", input_path));
  std::ifstream gimbal_file(fmt::format("{}.txt", input_path));
  if (!video.isOpened() || !gimbal_file) {
    std::cerr << fmt::format("failed to open {}.avi or {}.txt\n", input_path, input_path);
    return 1;
  }
  video.set(cv::CAP_PROP_POS_FRAMES, start_index);
  for (int i = 0; i < start_index; ++i) {
    GimbalSample skipped;
    if (!read_sample(gimbal_file, skipped)) return 1;
  }

  auto_aim::YOLO yolo(config, false);
  auto_aim::Solver solver(config);
  const auto yaml = YAML::LoadFile(config);
  const auto camera_values = yaml["camera_matrix"].as<std::vector<double>>();
  const auto distortion_values = yaml["distort_coeffs"].as<std::vector<double>>();
  const auto camera_rotation_values = yaml["R_camera2gimbal"].as<std::vector<double>>();
  const auto camera_translation_values = yaml["t_camera2gimbal"].as<std::vector<double>>();
  const auto imu_rotation_values = yaml["R_gimbal2imubody"].as<std::vector<double>>();
  const Eigen::Matrix<double, 3, 3, Eigen::RowMajor> camera_rotation_data(camera_rotation_values.data());
  const Eigen::Matrix3d camera_to_gimbal = camera_rotation_data;
  const Eigen::Vector3d camera_to_gimbal_translation(
    camera_translation_values[0], camera_translation_values[1], camera_translation_values[2]);
  const Eigen::Matrix<double, 3, 3, Eigen::RowMajor> imu_rotation_data(imu_rotation_values.data());
  const Eigen::Matrix3d gimbal_to_imu_body = imu_rotation_data;
  cv::Mat camera_matrix(3, 3, CV_64F, const_cast<double *>(camera_values.data()));
  cv::Mat distortion(1, static_cast<int>(distortion_values.size()), CV_64F,
                     const_cast<double *>(distortion_values.data()));
  camera_matrix = camera_matrix.clone();
  distortion = distortion.clone();
  tools::Exiter exiter;
  tools::Plotter plotter;
  std::optional<auto_aim::Armor> reference;
  GimbalSample sample;
  cv::Mat image;
  Summary pnp_summary;
  int uv_valid_count = 0, uvl_valid_count = 0;
  double uv_encode_total_ms = 0.0, uvl_encode_total_ms = 0.0;
  int filter_update_count = 0;
  double uv_nis_sum = 0.0, uv_nis_max = 0.0, uv_innovation_sum = 0.0;
  double uvl_innovation_sum = 0.0, uvl_iterations_sum = 0.0, uvl_step_sum = 0.0;
  double uv_to_pnp_position_sum = 0.0, uvl_to_pnp_position_sum = 0.0;
  double uv_to_pnp_yaw_sum = 0.0, uvl_to_pnp_yaw_sum = 0.0;
  double uv_to_pnp_position_max = 0.0, uvl_to_pnp_position_max = 0.0;
  int nonfinite_filter_states = 0;
  ErrorStats pnp_one_step_px, uv_one_step_px, uvl_one_step_px, uvl_angle_one_step_rad;
  ErrorStats uvl_center_one_step_px, uvl_length_one_step_px;
  ErrorStats pnp_yaw_step, uv_yaw_step, uvl_yaw_step;
  ErrorStats uv_yaw_vs_pnp, uvl_yaw_vs_pnp;
  double previous_pnp_yaw = 0.0, previous_uv_yaw = 0.0, previous_uvl_yaw = 0.0;
  bool has_previous_yaw = false;
  Eigen::Vector3d previous_pnp_xyz = Eigen::Vector3d::Zero();
  bool has_previous_pnp = false;
  double last_filter_time = 0.0;
  bool has_filter_time = false;
  std::optional<auto_aim::Target> pnp_filter;
  std::optional<DirectFeatureEkf> uv_filter;
  std::optional<AwakeningUvlFilter> uvl_filter;
  int processed = 0;
  int detected = 0;

  if (display) {
    try {
      cv::namedWindow("observation_compare", cv::WINDOW_NORMAL);
    } catch (const cv::Exception & e) {
      std::cerr << "display disabled: " << e.what() << "\n";
      display = false;
    }
  }

  for (int frame = start_index; !exiter.exit(); ++frame) {
    if (end_index > 0 && frame > end_index) break;
    if (!video.read(image) || !read_sample(gimbal_file, sample)) break;
    ++processed;
    solver.set_R_gimbal2world(sample.q);
    const auto armors = yolo.detect(image, frame);

    auto selected = armors.end();
    if (reference) {
      selected = std::find_if(armors.begin(), armors.end(), [&](const auto_aim::Armor & armor) {
        return armor.name == reference->name && armor.type == reference->type;
      });
    } else if (!armors.empty()) {
      selected = armors.begin();
    }

    nlohmann::json data;
    data["t"] = sample.t;
    data["frame"] = frame;
    data["measurement_valid"] = 0;
    data["pnp_valid"] = 0;
    data["uv_valid"] = 0;
    data["uvl_valid"] = 0;
    if (selected == armors.end()) {
      if (display) {
        cv::imshow("observation_compare", image);
        if (cv::waitKey(1) == 'q') break;
      }
      plotter.plot(data);
      continue;
    }
    ++detected;
    if (!reference) reference = *selected;
    auto armor = *selected;
    const auto pixels = armor_points(armor);

    const auto object_points = armor_model_points(armor.type);
    PoseFit shared_initial;
    const auto pnp_begin = std::chrono::steady_clock::now();
    shared_initial.valid = cv::solvePnP(
      object_points, armor.points, camera_matrix, distortion, shared_initial.rvec,
      shared_initial.tvec, false, cv::SOLVEPNP_IPPE);
    const auto pnp_end = std::chrono::steady_clock::now();
    const double pnp_ms = std::chrono::duration<double, std::milli>(pnp_end - pnp_begin).count();

    const auto uv_begin = std::chrono::steady_clock::now();
    const auto uv_observation = tools::uv::from_lightbar_points(pixels);
    const auto uv_end = std::chrono::steady_clock::now();
    const double uv_ms = std::chrono::duration<double, std::milli>(uv_end - uv_begin).count();

    const auto uvl_begin = std::chrono::steady_clock::now();
    const auto uvl_observation = tools::uvl::from_lightbar_points(pixels);
    const auto uvl_end = std::chrono::steady_clock::now();
    const double uvl_ms = std::chrono::duration<double, std::milli>(uvl_end - uvl_begin).count();

    std::vector<cv::Point2f> projected;
    cv::projectPoints(
      object_points, shared_initial.rvec, shared_initial.tvec, camera_matrix, distortion, projected);
    std::array<cv::Point2f, 4> projected_points{};
    if (projected.size() == projected_points.size())
      std::copy(projected.begin(), projected.end(), projected_points.begin());
    const double pnp_error = point_error(projected_points, *selected);
    const bool pnp_valid = shared_initial.valid && std::isfinite(pnp_error);
    const bool uv_valid = tools::uv::finite(uv_observation);
    const bool uvl_valid = tools::uvl::finite(uvl_observation);

    const Eigen::Matrix3d imu_body_to_world = sample.q.normalized().toRotationMatrix();
    const Eigen::Matrix3d gimbal_to_world =
      gimbal_to_imu_body.transpose() * imu_body_to_world * gimbal_to_imu_body;
    // Comparison-only path: use raw solvePnP for all three methods.
    // This intentionally disables SP's optimize_yaw() so the yaw convention is identical.
    const auto pnp_armor = armor_from_pose(
      armor, shared_initial, camera_to_gimbal, camera_to_gimbal_translation, gimbal_to_world);
    double pnp_jump = 0.0;
    if (has_previous_pnp) pnp_jump = (pnp_armor.xyz_in_world - previous_pnp_xyz).norm();
    previous_pnp_xyz = pnp_armor.xyz_in_world;
    has_previous_pnp = true;
    const auto timestamp = record_time(sample.t);
    if (pnp_valid && !pnp_filter) {
      pnp_filter = make_sp_target(pnp_armor, timestamp);
      uv_filter.emplace(
        *pnp_filter, FeatureModel::uv, armor.type, armor.name, camera_matrix, distortion,
        camera_to_gimbal, camera_to_gimbal_translation);
      uvl_filter.emplace(
        *pnp_filter, armor.type, armor.name, camera_matrix, distortion,
        camera_to_gimbal, camera_to_gimbal_translation);
      const auto seed_state = pnp_filter->ekf_x();
      const auto predicted_uv = uv_filter->observe_state(seed_state, gimbal_to_world);
      const auto predicted_uvl = uvl_filter->observe_state(seed_state, gimbal_to_world);
      const double seed_uv_residual = (uv_observation - predicted_uv).norm();
      const auto seed_uvl_delta = uvl_observation - predicted_uvl;
      const double seed_uvl_angle_left = tools::limit_rad(seed_uvl_delta[0]);
      const double seed_uvl_angle_right = tools::limit_rad(seed_uvl_delta[4]);
      std::cout << fmt::format(
        "seed geometry: frame={} armor_name={} type={} PnP_reproj={:.4f}px "
        "UV_feature_residual={:.4f} UVL_delta=[{:.4f},{:.2f}px,{:.2f}px,{:.2f}px; "
        "{:.4f},{:.2f}px,{:.2f}px,{:.2f}px]\n",
        frame, static_cast<int>(armor.name), static_cast<int>(armor.type), pnp_error,
        seed_uv_residual, seed_uvl_angle_left, seed_uvl_delta[1], seed_uvl_delta[2], seed_uvl_delta[3],
        seed_uvl_angle_right, seed_uvl_delta[5], seed_uvl_delta[6], seed_uvl_delta[7]);
      last_filter_time = sample.t;
      has_filter_time = true;
    } else if (pnp_valid) {
      const double dt = has_filter_time ? std::max(0.0, sample.t - last_filter_time) : 0.0;
      pnp_filter->predict(timestamp);
      uv_filter->predict(dt, armor.name);
      uvl_filter->predict(dt, gimbal_to_world);
      const auto pnp_predicted_state = pnp_filter->ekf_x();
      const auto uv_predicted_state = uv_filter->state();
      const auto uvl_predicted_state = uvl_filter->state();
      const int armor_count = target_armor_count(armor.type, armor.name);
      double pnp_pixel_error = std::numeric_limits<double>::infinity();
      double uv_pixel_error = std::numeric_limits<double>::infinity();
      double uvl_pixel_error = std::numeric_limits<double>::infinity();
      double uvl_angle_error = 0.0, uvl_center_error = 0.0, uvl_length_error = 0.0;
      for (int candidate_id = 0; candidate_id < armor_count; ++candidate_id) {
        const auto pnp_prediction = uv_filter->observe_state(
          pnp_predicted_state, gimbal_to_world, candidate_id);
        const auto uv_prediction = uv_filter->observe_state(
          uv_filter->state(), gimbal_to_world, candidate_id);
        const auto uvl_prediction = uvl_filter->observe_state(
          uvl_filter->state(), gimbal_to_world, candidate_id);
        const double candidate_pnp_error = point_rmse(uv_to_points(pnp_prediction), pixels);
        const double candidate_uv_error = point_rmse(uv_to_points(uv_prediction), pixels);
        const auto measured_uvl = tools::uvl::from_lightbar_points(pixels);
        const auto predicted_uvl = tools::uvl::from_lightbar_points(uvl_to_points(uvl_prediction));
        const auto uvl_delta = feature_difference(measured_uvl, predicted_uvl, FeatureModel::uvl);
        const double candidate_uvl_angle_error =
          0.5 * (std::abs(uvl_delta[0]) + std::abs(uvl_delta[4]));
        const double candidate_uvl_center_error =
          0.5 * std::hypot(uvl_delta[1], uvl_delta[2]) +
          0.5 * std::hypot(uvl_delta[5], uvl_delta[6]);
        const double candidate_uvl_length_error =
          0.5 * (std::abs(uvl_delta[3]) + std::abs(uvl_delta[7]));
        const double candidate_uvl_pixel_error = point_rmse(uvl_to_points(uvl_prediction), pixels);
        if (candidate_pnp_error < pnp_pixel_error) pnp_pixel_error = candidate_pnp_error;
        if (candidate_uv_error < uv_pixel_error) uv_pixel_error = candidate_uv_error;
        if (candidate_uvl_pixel_error < uvl_pixel_error) {
          uvl_pixel_error = candidate_uvl_pixel_error;
          uvl_angle_error = candidate_uvl_angle_error;
          uvl_center_error = candidate_uvl_center_error;
          uvl_length_error = candidate_uvl_length_error;
        }
      }
      pnp_filter->update(pnp_armor);
      const int armor_id = pnp_filter->last_id;
      pnp_one_step_px.add(pnp_pixel_error);
      uv_one_step_px.add(uv_pixel_error);
      uvl_one_step_px.add(uvl_pixel_error);
      uvl_angle_one_step_rad.add(uvl_angle_error);
      uvl_center_one_step_px.add(uvl_center_error);
      uvl_length_one_step_px.add(uvl_length_error);
      data["one_step_pnp_pixel_rmse"] = pnp_pixel_error;
      data["one_step_uv_pixel_rmse"] = uv_pixel_error;
      data["one_step_uvl_pixel_rmse"] = uvl_pixel_error;
      data["one_step_uvl_angle_error_rad"] = uvl_angle_error;
      data["one_step_uvl_center_error_px"] = uvl_center_error;
      data["one_step_uvl_length_error_px"] = uvl_length_error;
      if (uv_valid) uv_filter->update(uv_observation, gimbal_to_world, uv_observation[3], armor_id);
      if (uvl_valid) uvl_filter->update(uvl_observation, gimbal_to_world, armor_id);
      last_filter_time = sample.t;
      has_filter_time = true;
      ++filter_update_count;
    }
    pnp_summary.add(pnp_valid, pnp_error, pnp_jump, pnp_ms, 0.20);
    uv_valid_count += uv_valid ? 1 : 0;
    uvl_valid_count += uvl_valid ? 1 : 0;
    uv_encode_total_ms += uv_ms;
    uvl_encode_total_ms += uvl_ms;

    data["measurement_valid"] = 1;
    data["pnp_valid"] = pnp_valid ? 1 : 0;
    data["uv_valid"] = uv_valid ? 1 : 0;
    data["uvl_valid"] = uvl_valid ? 1 : 0;
    data["armor_id"] = 0;
    data["pnp_x"] = pnp_armor.xyz_in_world[0];
    data["pnp_y"] = pnp_armor.xyz_in_world[1];
    data["pnp_z"] = pnp_armor.xyz_in_world[2];
    data["pnp_yaw"] = pnp_armor.ypr_in_world[0];
    data["pnp_pitch"] = pnp_armor.ypr_in_world[1];
    data["pnp_reprojection_error_px"] = pnp_error;
    data["pnp_jump_m"] = pnp_jump;
    data["pnp_time_ms"] = pnp_ms;
    for (int i = 0; i < 8; ++i) {
      data[fmt::format("uv_{}", i)] = uv_observation[i];
      data[fmt::format("uvl_{}", i)] = uvl_observation[i];
    }
    data["uv_observation_time_ms"] = uv_ms;
    data["uvl_observation_time_ms"] = uvl_ms;
    if (pnp_filter) {
      const auto filtered = pnp_filter->armor_xyza_list().front().head<3>();
      data["ekf_pnp_x"] = filtered.x();
      data["ekf_pnp_y"] = filtered.y();
      data["ekf_pnp_z"] = filtered.z();
      data["ekf_pnp_yaw"] = pnp_filter->ekf_x()[6];
      data["ekf_pnp_vyaw"] = pnp_filter->ekf_x()[7];
      data["ekf_pnp_nis"] = pnp_filter->ekf().data.at("nis");
    }
    if (uv_filter) {
      const auto & state = uv_filter->state();
      const double current_uv_yaw = state[6];
      const Eigen::Vector3d filtered{
        state[0] - state[8] * std::cos(state[6]), state[2] - state[8] * std::sin(state[6]), state[4]};
      data["ekf_uv_x"] = filtered.x();
      data["ekf_uv_y"] = filtered.y();
      data["ekf_uv_z"] = filtered.z();
      data["ekf_uv_yaw"] = current_uv_yaw;
      data["ekf_uv_vyaw"] = state[7];
      data["ekf_uv_nis"] = uv_filter->filter().data.at("nis");
      data["ekf_uv_innovation_norm"] = uv_filter->residual_norm();
      if (!state.allFinite()) {
        ++nonfinite_filter_states;
      } else if (filter_update_count > 0) {
        const double nis = uv_filter->filter().data.at("nis");
        uv_nis_sum += nis;
        uv_nis_max = std::max(uv_nis_max, nis);
        uv_innovation_sum += uv_filter->residual_norm();
      }
      if (pnp_filter && state.allFinite()) {
        uv_yaw_vs_pnp.add(std::abs(tools::limit_rad(current_uv_yaw - pnp_filter->ekf_x()[6])));
      }
      if (has_previous_yaw) {
        uv_yaw_step.add(std::abs(tools::limit_rad(current_uv_yaw - previous_uv_yaw)));
      }
      previous_uv_yaw = current_uv_yaw;
    }
    if (uvl_filter) {
      const auto & state = uvl_filter->state();
      const Eigen::Vector3d filtered = uvl_filter->armor_center();
      const double current_uvl_yaw = uvl_filter->yaw();
      data["iekf_uvl_x"] = filtered.x();
      data["iekf_uvl_y"] = filtered.y();
      data["iekf_uvl_z"] = filtered.z();
      data["iekf_uvl_yaw"] = current_uvl_yaw;
      data["iekf_uvl_vyaw"] = state[7];
      data["iekf_uvl_iterations"] = uvl_filter->iterations();
      data["iekf_uvl_step_norm"] = uvl_filter->step_norm();
      data["iekf_uvl_innovation_norm"] = uvl_filter->residual_norm();
      if (!state.allFinite()) {
        ++nonfinite_filter_states;
      } else if (filter_update_count > 0) {
        uvl_innovation_sum += uvl_filter->residual_norm();
        uvl_iterations_sum += uvl_filter->iterations();
        uvl_step_sum += uvl_filter->step_norm();
      }
      if (pnp_filter && state.allFinite()) {
        const auto pnp_state = pnp_filter->ekf_x();
        const Eigen::Vector3d pnp_position = pnp_filter->armor_xyza_list().front().head<3>();
        const double position_error = (filtered - pnp_position).norm();
        const double yaw_error = std::abs(tools::limit_rad(current_uvl_yaw - pnp_state[6]));
        uvl_to_pnp_position_sum += position_error;
        uvl_to_pnp_yaw_sum += yaw_error;
        uvl_to_pnp_position_max = std::max(uvl_to_pnp_position_max, position_error);
      }
      if (has_previous_yaw) {
        pnp_yaw_step.add(std::abs(tools::limit_rad(pnp_armor.ypr_in_world[0] - previous_pnp_yaw)));
        uvl_yaw_step.add(std::abs(tools::limit_rad(current_uvl_yaw - previous_uvl_yaw)));
        uvl_yaw_vs_pnp.add(std::abs(tools::limit_rad(current_uvl_yaw - pnp_armor.ypr_in_world[0])));
      }
      previous_pnp_yaw = pnp_armor.ypr_in_world[0];
      previous_uvl_yaw = current_uvl_yaw;
      has_previous_yaw = true;
    }
    if (uv_filter && pnp_filter && uv_filter->state().allFinite()) {
      const auto & state = uv_filter->state();
      const Eigen::Vector3d filtered{
        state[0] - state[8] * std::cos(state[6]), state[2] - state[8] * std::sin(state[6]), state[4]};
      const Eigen::Vector3d pnp_position = pnp_filter->armor_xyza_list().front().head<3>();
      const double position_error = (filtered - pnp_position).norm();
      const double yaw_error = std::abs(tools::limit_rad(state[6] - pnp_filter->ekf_x()[6]));
      uv_to_pnp_position_sum += position_error;
      uv_to_pnp_yaw_sum += yaw_error;
      uv_to_pnp_position_max = std::max(uv_to_pnp_position_max, position_error);
    }
    if (display) {
      auto view = image.clone();
      for (int i = 0; i < 4; ++i) {
        cv::circle(view, pixels[i], 5, {0, 0, 255}, -1);
        cv::circle(view, projected_points[i], 5, {0, 255, 0}, 2);
      }
      cv::putText(
        view, fmt::format("frame {}  PnP {:.2f}px  UV/UVL direct feature update", frame, pnp_error),
        {20, 35}, cv::FONT_HERSHEY_SIMPLEX, 0.7, {255, 255, 255}, 2);
      cv::putText(
        view, "red=detected green=PnP", {20, 65},
        cv::FONT_HERSHEY_SIMPLEX, 0.6, {255, 255, 255}, 2);
      cv::imshow("observation_compare", view);
      if (cv::waitKey(1) == 'q') break;
    }
    plotter.plot(data);
  }

  if (display) cv::destroyAllWindows();

  std::cout << fmt::format(
    "processed={} detected={}\n"
    "PnP valid={:.1f}% solvePnP_avg_ms={:.4f} reprojection_avg_px={:.4f} position_jumps_over_0.20m={}\n"
    "UV  valid={:.1f}% feature_encode_avg_ms={:.4f} (filter update timing not measured)\n"
    "UVL valid={:.1f}% feature_encode_avg_ms={:.4f}\n"
    "After updates={}: UV NIS mean/max={:.3f}/{:.3f}, innovation mean={:.3f}; "
    "IEKF UVL iterations/step/innovation mean={:.2f}/{:.4g}/{:.3f}\n"
    "Filtered-state difference vs PnP mean pos/yaw: UV={:.4f}m/{:.4f}rad, "
    "UVL={:.4f}m/{:.4f}rad; max position diff UV/UVL={:.4f}/{:.4f}m; nonfinite states={}\n",
    processed, detected,
    processed == 0 ? 0.0 : 100.0 * pnp_summary.valid / processed,
    average_ms(pnp_summary, pnp_summary.valid), average_error(pnp_summary, pnp_summary.valid),
    pnp_summary.jumps,
    processed == 0 ? 0.0 : 100.0 * uv_valid_count / processed,
    uv_valid_count == 0 ? 0.0 : uv_encode_total_ms / uv_valid_count,
    processed == 0 ? 0.0 : 100.0 * uvl_valid_count / processed,
    uvl_valid_count == 0 ? 0.0 : uvl_encode_total_ms / uvl_valid_count,
    filter_update_count,
    filter_update_count == 0 ? 0.0 : uv_nis_sum / filter_update_count,
    uv_nis_max,
    filter_update_count == 0 ? 0.0 : uv_innovation_sum / filter_update_count,
    filter_update_count == 0 ? 0.0 : uvl_iterations_sum / filter_update_count,
    filter_update_count == 0 ? 0.0 : uvl_step_sum / filter_update_count,
    filter_update_count == 0 ? 0.0 : uvl_innovation_sum / filter_update_count,
    filter_update_count == 0 ? 0.0 : uv_to_pnp_position_sum / filter_update_count,
    filter_update_count == 0 ? 0.0 : uv_to_pnp_yaw_sum / filter_update_count,
    filter_update_count == 0 ? 0.0 : uvl_to_pnp_position_sum / filter_update_count,
    filter_update_count == 0 ? 0.0 : uvl_to_pnp_yaw_sum / filter_update_count,
    uv_to_pnp_position_max, uvl_to_pnp_position_max, nonfinite_filter_states);
  std::cout << fmt::format(
    "One-step prediction, n={}: pixel RMSE PnP={:.2f} UV={:.2f} UVL={:.2f}px; "
    "UVL angle mean/P95={:.4f}/{:.4f}rad, center mean/P95={:.2f}/{:.2f}px, "
    "length mean/P95={:.2f}/{:.2f}px\n",
    uv_one_step_px.values.size(), pnp_one_step_px.rmse(), uv_one_step_px.rmse(),
    uvl_one_step_px.rmse(),
    uvl_angle_one_step_rad.mean(), uvl_angle_one_step_rad.percentile(0.95),
    uvl_center_one_step_px.mean(), uvl_center_one_step_px.percentile(0.95),
    uvl_length_one_step_px.mean(), uvl_length_one_step_px.percentile(0.95));
  std::cout << fmt::format(
    "Yaw diagnostics, n={}: abs step mean/RMSE/P95 PnP={:.5f}/{:.5f}/{:.5f} "
    "UV={:.5f}/{:.5f}/{:.5f} UVL={:.5f}/{:.5f}/{:.5f} rad; "
    "UV-vs-PnP={:.5f}/{:.5f}/{:.5f} UVL-vs-PnP={:.5f}/{:.5f}/{:.5f} rad\n",
    uvl_yaw_step.values.size(), pnp_yaw_step.mean(), pnp_yaw_step.rmse(), pnp_yaw_step.percentile(0.95),
    uv_yaw_step.mean(), uv_yaw_step.rmse(), uv_yaw_step.percentile(0.95),
    uvl_yaw_step.mean(), uvl_yaw_step.rmse(), uvl_yaw_step.percentile(0.95),
    uv_yaw_vs_pnp.mean(), uv_yaw_vs_pnp.rmse(), uv_yaw_vs_pnp.percentile(0.95),
    uvl_yaw_vs_pnp.mean(), uvl_yaw_vs_pnp.rmse(), uvl_yaw_vs_pnp.percentile(0.95));
  return 0;
}
