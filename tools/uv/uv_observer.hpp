#ifndef TOOLS_UV_UV_OBSERVER_HPP
#define TOOLS_UV_UV_OBSERVER_HPP

#include <Eigen/Dense>
#include <opencv2/core/types.hpp>

#include <array>

namespace tools::uv
{
using Observation = Eigen::Matrix<double, 8, 1>;

Observation from_lightbar_points(
  const std::array<cv::Point2f, 4> & points);

double residual_norm(const Observation & predicted, const Observation & measured);

bool finite(const Observation & observation);
}  // namespace tools::uv

#endif
