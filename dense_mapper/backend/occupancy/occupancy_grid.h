#ifndef VSLAM_DENSE_MAPPER_OCCUPANCY_GRID_H
#define VSLAM_DENSE_MAPPER_OCCUPANCY_GRID_H

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include <Eigen/Core>

#include "dense_mapper/backend/occupancy/local_grid.h"
#include "dense_mapper/common/dense_config.h"
#include "dense_mapper/common/map_update.h"

namespace vslam
{
namespace dense
{

/// Global 2D grid assembled from keyframe-local grids. Per cell it keeps raw
/// hit/miss observation counts, so a LocalGrid can be removed or moved after a
/// loop closure without rebuilding the whole map. Log-odds are computed only
/// when a snapshot is published/saved.
class OccupancyGrid
{
public:
  explicit OccupancyGrid(const DenseConfig &config);

  void clear();
  bool empty() const { return !has_bounds_; }

  /// Add/remove one local grid at a keyframe pose. remove() is exact: it
  /// decrements a hit for obstacle cells and a miss for free/ground cells.
  void add(const LocalGrid &local, const Eigen::Vector2d &camera_xy, float yaw_now);
  void remove(const LocalGrid &local, const Eigen::Vector2d &camera_xy, float yaw_now);

  /// Thresholded snapshot in the world/map frame; null when nothing was added.
  std::shared_ptr<const DenseOccupancyGrid> snapshot() const;

  /// Exact count persistence for use_saved_map.
  bool writeBinary(const std::filesystem::path &path, uint64_t generation) const;
  bool readBinary(const std::filesystem::path &path, uint64_t *generation);

private:
  void update(const LocalGrid &local, const Eigen::Vector2d &camera_xy, float yaw_now, bool add);
  void ensureBounds(int min_x, int min_y, int max_x, int max_y);
  size_t index(int ix, int iy) const;

  const DenseConfig config_;
  const double hit_weight_;
  const double miss_weight_;
  const double min_log_odds_;
  const double max_log_odds_;

  bool has_bounds_ = false;
  int origin_ix_ = 0;
  int origin_iy_ = 0;
  int width_ = 0;
  int height_ = 0;
  std::vector<uint32_t> hits_;
  std::vector<uint32_t> misses_;
  mutable uint64_t revision_ = 0;
};

} // namespace dense
} // namespace vslam

#endif
