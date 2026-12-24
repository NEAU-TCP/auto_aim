#ifndef AUTO_AIM__IMAGE_ORIENTATION_HPP
#define AUTO_AIM__IMAGE_ORIENTATION_HPP

#include <list>
#include <opencv2/opencv.hpp>

#include "armor.hpp"

namespace auto_aim
{
class ImageOrientation
{
public:
  ImageOrientation() : rotate_180_(false) {}
  explicit ImageOrientation(bool rotate_180);

  cv::Mat prepare(const cv::Mat & raw_img) const;
  void restore(std::list<Armor> & armors, cv::Size raw_size) const;

private:
  bool rotate_180_;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__IMAGE_ORIENTATION_HPP
