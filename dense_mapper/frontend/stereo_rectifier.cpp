#include "dense_mapper/frontend/stereo_rectifier.h"

#include <algorithm>
#include <cmath>

#include <Eigen/Geometry>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include "utils/print.h"

namespace vslam
{
namespace
{

Eigen::Matrix4d MatFromRowMajor(const double *m)
{
  Eigen::Matrix4d T;
  for (int r = 0; r < 4; ++r)
  {
    for (int c = 0; c < 4; ++c)
    {
      T(r, c) = m[r * 4 + c];
    }
  }
  return T;
}

cv::Mat CameraMatrix(const CameraParams &cam)
{
  cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
  K.at<double>(0, 0) = cam.fx;
  K.at<double>(1, 1) = cam.fy;
  K.at<double>(0, 2) = cam.cx;
  K.at<double>(1, 2) = cam.cy;
  return K;
}

cv::Mat Distortion(const CameraParams &cam)
{
  return (cv::Mat_<double>(4, 1) << cam.k1, cam.k2, cam.k3, cam.k4);
}

} // namespace

bool StereoRectifier::init(const std::vector<CameraParams> &cameras, const int rect_width,
                           const int rect_height, const double rect_fov_deg)
{
  ready_ = false;
  if (cameras.size() < 2 || rect_width <= 0 || rect_height <= 0)
  {
    PRINT_WARNING("[DENSE]: stereo rectification needs two cameras\n");
    return false;
  }
  const CameraParams &left = cameras[0];
  const CameraParams &right = cameras[1];
  if (left.width <= 0 || left.height <= 0 || right.width <= 0 || right.height <= 0)
  {
    PRINT_ERROR("[DENSE]: stereo calibration has an invalid resolution\n");
    return false;
  }
  if (left.width != right.width || left.height != right.height)
  {
    // cv::stereoRectify takes one image size for both cameras.
    PRINT_ERROR("[DENSE]: stereo cameras differ in resolution (%dx%d vs %dx%d)\n", left.width,
                left.height, right.width, right.height);
    return false;
  }

  const Eigen::Matrix4d T_right_left =
      MatFromRowMajor(right.T_cam_imu) * MatFromRowMajor(left.T_cam_imu).inverse();
  cv::Mat R(3, 3, CV_64F);
  cv::Mat t(3, 1, CV_64F);
  for (int r = 0; r < 3; ++r)
  {
    for (int c = 0; c < 3; ++c)
    {
      R.at<double>(r, c) = T_right_left(r, c);
    }
    t.at<double>(r) = T_right_left(r, 3);
  }

  const cv::Size raw_size(left.width, left.height);
  const cv::Size rect_size(rect_width, rect_height);
  cv::Mat R1, R2, P1, P2, Q;
  const bool fisheye = left.distortion_model == "equidistant" ||
                       right.distortion_model == "equidistant";
  try
  {
    if (fisheye)
    {
      const cv::Mat K_left = CameraMatrix(left);
      const cv::Mat D_left = Distortion(left);
      const cv::Mat K_right = CameraMatrix(right);
      const cv::Mat D_right = Distortion(right);
      const auto rectify_fisheye = [&](double fov_scale) {
        cv::fisheye::stereoRectify(K_left, D_left, K_right, D_right, raw_size, R, t, R1, R2, P1, P2,
                                   Q, cv::CALIB_ZERO_DISPARITY, rect_size, 0.0, fov_scale);
      };
      // Full source FOV first; fov_scale is refined until fx matches the
      // requested horizontal field of view.
      double fov_scale = 1.0;
      rectify_fisheye(fov_scale);
      constexpr double kPi = 3.14159265358979323846;
      if (rect_fov_deg > 1.0 && rect_fov_deg < 179.0)
      {
        const double target_fx =
            0.5 * static_cast<double>(rect_width) / std::tan(0.5 * rect_fov_deg * kPi / 180.0);
        for (int iteration = 0; iteration < 2; ++iteration)
        {
          const double achieved = P1.at<double>(0, 0);
          if (achieved <= 0.0 || target_fx <= 0.0)
          {
            break;
          }
          // For the fisheye rectification, fx scales as 1 / fov_scale.
          fov_scale = std::clamp(fov_scale * achieved / target_fx, 1e-3, 100.0);
          rectify_fisheye(fov_scale);
        }
        const double achieved = P1.at<double>(0, 0);
        if (std::abs(achieved - target_fx) > 0.05 * target_fx)
        {
          PRINT_WARNING("[DENSE]: fisheye FOV %.1f deg gave fx=%.2f (target %.2f)\n", rect_fov_deg,
                        achieved, target_fx);
        }
      }
      // OpenCV keeps the raw principal point when newImageSize differs; center
      // it so the source FOV is not offset in the engine canvas. Shifting P1
      // and P2 by the same amount preserves zero disparity.
      P1.at<double>(0, 2) = 0.5 * rect_width;
      P1.at<double>(1, 2) = 0.5 * rect_height;
      P2.at<double>(0, 2) = 0.5 * rect_width;
      P2.at<double>(1, 2) = 0.5 * rect_height;
      if (!Q.empty())
      {
        Q.at<double>(0, 3) = -0.5 * rect_width;
        Q.at<double>(1, 3) = -0.5 * rect_height;
      }
      cv::fisheye::initUndistortRectifyMap(K_left, D_left, R1, P1, rect_size, CV_32FC1, map1_left_,
                                           map2_left_);
      cv::fisheye::initUndistortRectifyMap(K_right, D_right, R2, P2, rect_size, CV_32FC1,
                                           map1_right_, map2_right_);
    }
    else
    {
      cv::stereoRectify(CameraMatrix(left), Distortion(left), CameraMatrix(right),
                        Distortion(right), raw_size, R, t, R1, R2, P1, P2, Q,
                        cv::CALIB_ZERO_DISPARITY, -1, rect_size);
      cv::initUndistortRectifyMap(CameraMatrix(left), Distortion(left), R1, P1, rect_size,
                                  CV_32FC1, map1_left_, map2_left_);
      cv::initUndistortRectifyMap(CameraMatrix(right), Distortion(right), R2, P2, rect_size,
                                  CV_32FC1, map1_right_, map2_right_);
    }
  }
  catch (const cv::Exception &e)
  {
    PRINT_ERROR("[DENSE]: stereoRectify failed: %s\n", e.what());
    return false;
  }

  fx_ = static_cast<float>(P1.at<double>(0, 0));
  fy_ = static_cast<float>(P1.at<double>(1, 1));
  cx_ = static_cast<float>(P1.at<double>(0, 2));
  cy_ = static_cast<float>(P1.at<double>(1, 2));
  const double px = P2.at<double>(0, 0);
  baseline_ = px == 0.0 ? 0.f : static_cast<float>(std::abs(P2.at<double>(0, 3) / px));
  for (int r = 0; r < 3; ++r)
  {
    for (int c = 0; c < 3; ++c)
    {
      rect_from_left_(r, c) = R1.at<double>(r, c);
    }
  }
  width_ = rect_width;
  height_ = rect_height;
  raw_width_ = left.width;
  raw_height_ = left.height;
  ready_ = fx_ > 1.f && baseline_ > 1e-4f;
  if (ready_)
  {
    const double hfov = 2.0 * std::atan(0.5 * width_ / fx_) * 180.0 / 3.14159265358979323846;
    PRINT_INFO("[DENSE]: rectified camera %dx%d fx=%.2f fy=%.2f baseline=%.4f m hfov=%.1f deg\n",
               width_, height_, fx_, fy_, baseline_, hfov);
  }
  else
  {
    PRINT_ERROR("[DENSE]: rectified camera is degenerate (fx=%.2f baseline=%.4f)\n", fx_,
                baseline_);
  }
  return ready_;
}

bool StereoRectifier::rectify(const cv::Mat &left, const cv::Mat &right, cv::Mat *left_rect,
                              cv::Mat *right_rect, cv::Mat *valid_mask) const
{
  if (!ready_ || left.empty() || right.empty() || left_rect == nullptr || right_rect == nullptr)
  {
    return false;
  }
  if (left.cols != raw_width_ || left.rows != raw_height_ || right.cols != raw_width_ ||
      right.rows != raw_height_)
  {
    // The remap tables were built for the calibration size; another stream
    // resolution would silently produce wrong depth.
    if (!size_warned_)
    {
      PRINT_ERROR("[DENSE]: stereo images are %dx%d / %dx%d but the calibration is %dx%d; "
                  "dense depth is disabled\n",
                  left.cols, left.rows, right.cols, right.rows, raw_width_, raw_height_);
      size_warned_ = true;
    }
    return false;
  }
  cv::remap(left, *left_rect, map1_left_, map2_left_, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 0);
  cv::remap(right, *right_rect, map1_right_, map2_right_, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 0);
  if (valid_mask != nullptr)
  {
    cv::Mat ones(left.size(), CV_8U, cv::Scalar(255));
    cv::remap(ones, *valid_mask, map1_left_, map2_left_, cv::INTER_NEAREST, cv::BORDER_CONSTANT, 0);
    if (!coverage_warned_)
    {
      coverage_warned_ = true;
      const double coverage =
          static_cast<double>(cv::countNonZero(*valid_mask)) / (width_ * height_);
      if (coverage < 0.5)
      {
        PRINT_WARNING("[DENSE]: only %.0f%% of the rectified image is valid; check "
                      "dense_rect_width/height and dense_rect_fov_deg\n",
                      100.0 * coverage);
      }
    }
  }
  return true;
}

} // namespace vslam
