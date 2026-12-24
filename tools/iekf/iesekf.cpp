#include "iesekf.hpp"

namespace tools
{
IteratedExtendedKalmanFilter::IteratedExtendedKalmanFilter(
  const StateTransition & f, const StateJacobian & calculate_f,
  const Observation & h, const ObservationJacobian & calculate_h,
  const ProcessNoise & update_q, const MeasurementNoise & update_r,
  const MeasurementSubtract & z_subtract,
  const State & x0, const StateMatrix & p0, const StateAdd & x_add,
  const StateSubtract & x_subtract, int max_iter, double stop_threshold)
: f_(f),
  calculate_f_(calculate_f),
  h_(h),
  calculate_h_(calculate_h),
  update_q_(update_q),
  update_r_(update_r),
  z_subtract_(z_subtract),
  x_add_(x_add),
  x_subtract_(x_subtract),
  x_(x0),
  p_(p0),
  max_iter_(max_iter),
  stop_threshold_(stop_threshold)
{
}

IteratedExtendedKalmanFilter::State IteratedExtendedKalmanFilter::predict(double dt)
{
  const auto f = calculate_f_(x_, dt);
  x_ = f_(x_, dt);
  p_ = f * p_ * f.transpose() + update_q_(x_, dt);
  x_prior_ = x_;
  p_prior_ = p_;
  return x_;
}

IteratedExtendedKalmanFilter::State IteratedExtendedKalmanFilter::update(
  const Measurement & z, int id)
{
  const auto r = update_r_(z);
  State current = x_prior_;
  StateMatrix k = StateMatrix::Zero(x_.rows(), z.rows());
  MeasurementMatrix h = MeasurementMatrix::Zero(z.rows(), x_.rows());
  last_iterations_ = 0;
  last_step_norm_ = 0.0;

  for (int i = 0; i < max_iter_; ++i) {
    h = calculate_h_(current, id);
    const auto s = h * p_prior_ * h.transpose() + r;
    k = p_prior_ * h.transpose() * s.inverse();
    const auto innovation = z_subtract_(z, h_(current, id));
    const auto prior_error = x_subtract_(x_prior_, current);
    const auto next = x_add_(x_prior_, k * (innovation + h * prior_error));
    last_iterations_ = i + 1;
    last_step_norm_ = x_subtract_(next, current).norm();
    if (last_step_norm_ < stop_threshold_) {
      current = next;
      break;
    }
    current = next;
  }

  x_ = current;
  p_ = (StateMatrix::Identity(x_.rows(), x_.rows()) - k * h) * p_prior_;
  return x_;
}

const IteratedExtendedKalmanFilter::State & IteratedExtendedKalmanFilter::state() const
{
  return x_;
}

const IteratedExtendedKalmanFilter::StateMatrix &
IteratedExtendedKalmanFilter::covariance() const
{
  return p_;
}

int IteratedExtendedKalmanFilter::last_iterations() const
{
  return last_iterations_;
}

double IteratedExtendedKalmanFilter::last_step_norm() const
{
  return last_step_norm_;
}
}  // namespace tools
