#include "image_orientation.hpp"

namespace auto_aim
{

ImageOrientation::ImageOrientation(bool rotate_180) : rotate_180_(rotate_180) {}

cv::Mat ImageOrientation::prepare(const cv::Mat & raw_img) const
{
  if (!rotate_180_) return raw_img;

  cv::Mat upright;
  cv::rotate(raw_img, upright, cv::ROTATE_180);
  return upright;
}

void ImageOrientation::restore(std::list<Armor> & armors, cv::Size raw_size) const
{
  if (!rotate_180_) return;

  const double W = static_cast<double>(raw_size.width);
  const double H = static_cast<double>(raw_size.height);

  for (auto & armor : armors) {
    // 翻转关键点坐标：x_raw = W - 1 - x_upright
    for (auto & p : armor.points) {
      p.x = W - 1.0f - p.x;
      p.y = H - 1.0f - p.y;
    }

    // 翻转中心
    armor.center.x = W - 1.0f - armor.center.x;
    armor.center.y = H - 1.0f - armor.center.y;

    // 翻转 bounding box（保持宽高不变）
    armor.box.x = static_cast<int>(W - 1.0 - (armor.box.x + armor.box.width));
    armor.box.y = static_cast<int>(H - 1.0 - (armor.box.y + armor.box.height));

    // 重算归一化中心
    armor.center_norm.x = static_cast<float>(armor.center.x / W);
    armor.center_norm.y = static_cast<float>(armor.center.y / H);
  }
}

}  // namespace auto_aim
