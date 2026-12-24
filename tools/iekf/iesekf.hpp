#ifndef TOOLS_IEKF_IESEKF_HPP
#define TOOLS_IEKF_IESEKF_HPP

#include <Eigen/Dense>

#include <functional>

namespace tools
{
class IteratedExtendedKalmanFilter
{
public:
  using State = Eigen::VectorXd;
  using Measurement = Eigen::VectorXd;
  using StateMatrix = Eigen::MatrixXd;
  using MeasurementMatrix = Eigen::MatrixXd;
  using StateTransition = std::function<State(const State &, double)>;
  using StateJacobian = std::function<StateMatrix(const State &, double)>;
  using Observation = std::function<Measurement(const State &, int)>;
  using ObservationJacobian = std::function<MeasurementMatrix(const State &, int)>;
  using ProcessNoise = std::function<StateMatrix(const State &, double)>;
  using MeasurementNoise = std::function<MeasurementMatrix(const Measurement &)>;
  using MeasurementSubtract = std::function<Measurement(const Measurement &, const Measurement &)>;
  using StateAdd = std::function<State(const State &, const State &)>;
  using StateSubtract = std::function<State(const State &, const State &)>;

  IteratedExtendedKalmanFilter(
    const StateTransition & f, const StateJacobian & calculate_f,
    const Observation & h, const ObservationJacobian & calculate_h,
    const ProcessNoise & update_q, const MeasurementNoise & update_r,
    const MeasurementSubtract & z_subtract,
    const State & x0, const StateMatrix & p0, const StateAdd & x_add,
    const StateSubtract & x_subtract, int max_iter = 5, double stop_threshold = 1e-4);

  State predict(double dt);
  State update(const Measurement & z, int id);

  const State & state() const;
  const StateMatrix & covariance() const;
  int last_iterations() const;
  double last_step_norm() const;

private:
  StateTransition f_;
  StateJacobian calculate_f_;
  Observation h_;
  ObservationJacobian calculate_h_;
  ProcessNoise update_q_;
  MeasurementNoise update_r_;
  MeasurementSubtract z_subtract_;
  StateAdd x_add_;
  StateSubtract x_subtract_;
  State x_;
  State x_prior_;
  StateMatrix p_;
  StateMatrix p_prior_;
  int max_iter_;
  double stop_threshold_;
  int last_iterations_ = 0;
  double last_step_norm_ = 0.0;
};
}  // namespace tools

#endif
