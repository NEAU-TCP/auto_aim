#include "uvl_observer.hpp"

#include <cmath>

namespace tools::uvl
{
namespace
{
Eigen::Vector4d make_lightbar(const cv::Point2f & top, const cv::Point2f & bottom)
{
  const Eigen::Vector2d delta(top.x - bottom.x, top.y - bottom.y);
  const Eigen::Vector2d center((top.x + bottom.x) * 0.5, (top.y + bottom.y) * 0.5);
  Eigen::Vector4d result;
  result << std::atan2(delta.x(), delta.y()), center.x(), center.y(), delta.norm();
  return result;
}
}  // namespace

Observation from_lightbar_points(const std::array<cv::Point2f, 4> & points)
{
  Observation z;
  z.segment<4>(0) = make_lightbar(points[0], points[3]);
  z.segment<4>(4) = make_lightbar(points[1], points[2]);
  return z;
}

double residual_norm(const Observation & predicted, const Observation & measured)
{
  Observation residual = measured - predicted;
  residual[0] = std::atan2(std::sin(residual[0]), std::cos(residual[0]));
  residual[4] = std::atan2(std::sin(residual[4]), std::cos(residual[4]));
  return residual.norm();
}

bool finite(const Observation & observation)
{
  return observation.allFinite();
}
}  // namespace tools::uvl
