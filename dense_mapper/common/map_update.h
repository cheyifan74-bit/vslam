#ifndef VSLAM_DENSE_MAPPER_DENSE_UPDATE_H
#define VSLAM_DENSE_MAPPER_DENSE_UPDATE_H

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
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

/// 2D occupancy grid in a map frame. data is row-major, starting at the
/// lower-left cell: -1 unknown, 0 free, 100 occupied.
struct DenseOccupancyGrid
{
  std::string frame_id = "global";
  int width = 0;
  int height = 0;
  float resolution = 0.05f;
  /// World coordinate of the lower-left corner of cell (0,0).
  float origin_x = 0.f;
  float origin_y = 0.f;
  std::vector<int8_t> data;
  uint64_t revision = 0;
};

/// One map update published by a backend. The surface fields are used by the
/// TSDF backend; the grid field is used by the occupancy backend.
struct DenseUpdate
{
  /// Submaps whose surface or pose changed since the previous update.
  std::vector<std::shared_ptr<const DenseSubmapCloud>> changed;
  std::vector<uint32_t> removed;
  /// Every current submap, for full-map consumers and late subscribers.
  std::vector<std::shared_ptr<const DenseSubmapCloud>> submaps;
  float point_size_m = 0.02f;
  /// Optional 2D occupancy grid (occupancy2d backend).
  std::shared_ptr<const DenseOccupancyGrid> grid;
};

/// Called on the fusion thread by a map backend; the receiver should only keep
/// the pointer.
using DenseUpdateCallback = std::function<void(std::shared_ptr<const DenseUpdate>)>;

} // namespace vslam

#endif
