#ifndef VSLAM_DENSE_MAPPER_DENSE_UPDATE_H
#define VSLAM_DENSE_MAPPER_DENSE_UPDATE_H

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include <Eigen/Core>

namespace vslam
{

struct DenseCloud
{
  std::vector<Eigen::Vector3f> xyz;
  std::vector<uint8_t> rgb;
};

/// Surface of one submap, in the submap frame. world = R(q) * p + t.
struct DenseSubmapCloud
{
  uint32_t id = 0;
  float q_world_submap[4] = {0, 0, 0, 1}; ///< xyzw
  float t_world_submap[3] = {0, 0, 0};
  /// Shared between updates when only the submap pose changed.
  std::shared_ptr<const DenseCloud> points;
};

/// One map update published by a backend. The surface fields are used by the
/// TSDF backend; future backends add their own representation alongside.
struct DenseUpdate
{
  /// Submaps whose surface or pose changed since the previous update.
  std::vector<std::shared_ptr<const DenseSubmapCloud>> changed;
  std::vector<uint32_t> removed;
  /// Every current submap, for full-map consumers and late subscribers.
  std::vector<std::shared_ptr<const DenseSubmapCloud>> submaps;
  float point_size_m = 0.02f;
};

/// Called on the fusion thread by a map backend; the receiver should only keep
/// the pointer.
using DenseUpdateCallback = std::function<void(std::shared_ptr<const DenseUpdate>)>;

} // namespace vslam

#endif
