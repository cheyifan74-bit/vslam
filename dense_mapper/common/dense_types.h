#ifndef VSLAM_DENSE_MAPPER_DENSE_TYPES_H
#define VSLAM_DENSE_MAPPER_DENSE_TYPES_H

#include <chrono>
#include <cmath>

#include "dense_mapper/common/rigid.h"

namespace vslam
{
namespace dense
{

constexpr double kPi = 3.14159265358979323846;

using Clock = std::chrono::steady_clock;

inline double MsSince(const Clock::time_point &start)
{
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

/// For two camera_from_X transforms: did the camera move by more than the thresholds?
inline bool Moved(const Rigid &a, const Rigid &b, double trans_m, double rot_deg)
{
  const double moved = (a.inverse().t - b.inverse().t).norm();
  const double turned = a.q.angularDistance(b.q) * 180.0 / kPi;
  return moved >= trans_m || turned >= rot_deg;
}

} // namespace dense
} // namespace vslam

#endif
