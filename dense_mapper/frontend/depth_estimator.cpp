#include "dense_mapper/frontend/depth_estimator.h"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

#include "dense_mapper/common/dense_types.h"
#include "utils/print.h"

namespace vslam
{
namespace dense
{
namespace
{

cv::Mat ToRgb(const cv::Mat &image)
{
  cv::Mat rgb;
  switch (image.channels())
  {
  case 1:
    cv::cvtColor(image, rgb, cv::COLOR_GRAY2RGB);
    break;
  case 3:
    cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);
    break;
  case 4:
    cv::cvtColor(image, rgb, cv::COLOR_BGRA2RGB);
    break;
  default:
    return cv::Mat();
  }
  return rgb;
}

} // namespace

bool DepthEstimator::init(const std::vector<CameraParams> &cameras)
{
  if (!rectifier_.init(cameras, config_.rect_width, config_.rect_height,
                       config_.rect_fov_deg))
  {
    return false;
  }
  engine_.load(config_.engine_path, config_.rect_width, config_.rect_height);
  return true;
}

Eigen::Matrix3d DepthEstimator::rectFromLeft() const
{
  const cv::Matx33d &R_rect = rectifier_.rectFromLeft();
  return Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(R_rect.val);
}

Rigid DepthEstimator::rectifiedPose(const Rigid &cam_from_world) const
{
  const Eigen::Matrix3d R1 = rectFromLeft();
  const Rigid &left = cam_from_world;
  Rigid out;
  out.q = Eigen::Quaterniond(R1 * left.q.toRotationMatrix()).normalized();
  out.t = R1 * left.t;
  return out;
}

bool DepthEstimator::build(const StereoKeyframe &keyframe, DepthFrame *frame)
{
  if (frame == nullptr || !engine_.ready() || keyframe.left.empty() || keyframe.right.empty())
  {
    return false;
  }
  const auto start = Clock::now();
  cv::Mat left_rect;
  cv::Mat right_rect;
  cv::Mat valid;
  if (!rectifier_.rectify(keyframe.left, keyframe.right, &left_rect, &right_rect, &valid))
  {
    return false;
  }
  const cv::Mat left_rgb = ToRgb(left_rect);
  const cv::Mat right_rgb = ToRgb(right_rect);
  if (left_rgb.empty() || right_rgb.empty())
  {
    PRINT_WARNING("[DENSE]: unsupported keyframe image type (%d channels)\n",
                  left_rect.channels());
    return false;
  }
  std::vector<float> disparity;
  std::vector<float> occlusion;
  std::vector<float> confidence;
  if (!engine_.infer(left_rgb, right_rgb, &disparity, &occlusion, &confidence))
  {
    return false;
  }
  const double infer_ms = MsSince(start);
  const Rigid pose = rectifiedPose(keyframe.cam_from_world);
  frame->image_id = keyframe.image_id;
  frame->q = pose.q;
  frame->t = pose.t;
  frame->width = rectifier_.width();
  frame->height = rectifier_.height();
  frame->fx = rectifier_.fx();
  frame->fy = rectifier_.fy();
  frame->cx = rectifier_.cx();
  frame->cy = rectifier_.cy();
  frame->baseline = rectifier_.baseline();
  const int width = frame->width;
  const int height = frame->height;
  const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
  frame->depth_mm.assign(pixels, 0);
  frame->conf.assign(pixels, 0);
  frame->gray.assign(pixels, 0);
  cv::Mat gray;
  switch (left_rect.channels())
  {
  case 1:
    gray = left_rect;
    break;
  case 3:
    cv::cvtColor(left_rect, gray, cv::COLOR_BGR2GRAY);
    break;
  case 4:
    cv::cvtColor(left_rect, gray, cv::COLOR_BGRA2GRAY);
    break;
  default:
    PRINT_WARNING("[DENSE]: unsupported keyframe image type (%d channels)\n",
                  left_rect.channels());
    return false;
  }
  std::vector<float> depth(pixels, 0.f);
  std::vector<float> weight(pixels, 0.f);
  int saturated = 0;
  const bool has_valid = !valid.empty();
  for (int y = 0; y < height; ++y)
  {
    const uint8_t *valid_row = has_valid ? valid.ptr<uint8_t>(y) : nullptr;
    const uint8_t *gray_row = gray.ptr<uint8_t>(y);
    for (int x = 0; x < width; ++x)
    {
      const size_t i = static_cast<size_t>(y) * width + x;
      if ((has_valid && valid_row[x] == 0) || !std::isfinite(disparity[i]) ||
          disparity[i] < 0.5f || occlusion[i] < static_cast<float>(config_.min_visible) ||
          confidence[i] < static_cast<float>(config_.min_confidence))
      {
        continue;
      }
      if (config_.saturate_gray > 0 &&
          gray_row[x] >= static_cast<uint8_t>(config_.saturate_gray))
      {
        ++saturated;
        continue;
      }
      const double d = static_cast<double>(frame->fx) * frame->baseline / disparity[i];
      if (d < config_.min_range_m || d > config_.max_range_m)
      {
        continue;
      }
      float w = std::clamp(confidence[i], 0.f, 1.f);
      if (config_.weight_reference_range_m > 0.0)
      {
        const double z_ref = config_.weight_reference_range_m;
        const double scale = (z_ref / d) * (z_ref / d);
        w = static_cast<float>(std::min(1.0, scale) * w);
      }
      depth[i] = static_cast<float>(d);
      weight[i] = w;
    }
  }
  int edges = 0;
  if (config_.edge_ratio > 0.0)
  {
    const float ratio = static_cast<float>(config_.edge_ratio);
    std::vector<uint8_t> drop(pixels, 0);
    for (int y = 0; y < height; ++y)
    {
      for (int x = 0; x < width; ++x)
      {
        const size_t i = static_cast<size_t>(y) * width + x;
        const float d = depth[i];
        if (d <= 0.f)
        {
          continue;
        }
        const float limit = ratio * d;
        const auto jump = [&](int nx, int ny) {
          if (nx < 0 || ny < 0 || nx >= width || ny >= height)
          {
            return false;
          }
          const float other = depth[static_cast<size_t>(ny) * width + nx];
          return other > 0.f && std::abs(other - d) > limit;
        };
        if (jump(x - 1, y) || jump(x + 1, y) || jump(x, y - 1) || jump(x, y + 1))
        {
          drop[i] = 1;
        }
      }
    }
    for (size_t i = 0; i < pixels; ++i)
    {
      if (drop[i] != 0)
      {
        depth[i] = 0.f;
        ++edges;
      }
    }
  }
  int kept = 0;
  for (int y = 0; y < height; ++y)
  {
    const uint8_t *gray_row = gray.ptr<uint8_t>(y);
    for (int x = 0; x < width; ++x)
    {
      const size_t i = static_cast<size_t>(y) * width + x;
      if (depth[i] <= 0.f)
      {
        continue;
      }
      frame->depth_mm[i] = static_cast<uint16_t>(std::min(depth[i] * 1000.0, 65535.0));
      frame->conf[i] = static_cast<uint8_t>(std::clamp(weight[i], 0.f, 1.f) * 255.f);
      frame->gray[i] = gray_row[x];
      ++kept;
    }
  }
  PRINT_INFO("[DENSE]: image %u depth pixels=%d / %zu saturated=%d edge=%d infer=%.0fms\n",
             keyframe.image_id, kept, pixels, saturated, edges, infer_ms);
  return kept > 0;
}

} // namespace dense
} // namespace vslam
