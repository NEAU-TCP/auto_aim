#include "uv_observer.hpp"

#include <cmath>

namespace tools::uv
{
Observation from_lightbar_points(const std::array<cv::Point2f, 4> & points)
{
  Observation z;
  z << points[0].x, points[0].y, points[3].x, points[3].y,
    points[1].x, points[1].y, points[2].x, points[2].y;
  return z;
}

double residual_norm(const Observation & predicted, const Observation & measured)
{
  return (predicted - measured).norm();
}

bool finite(const Observation & observation)
{
  return observation.allFinite();
}
}  // namespace tools::uv
