#ifndef VSLAM_DENSE_MAPPER_OCCUPANCY_LOCAL_GRID_H
#define VSLAM_DENSE_MAPPER_OCCUPANCY_LOCAL_GRID_H

#include <cstdint>
#include <filesystem>
#include <vector>

#include <Eigen/Core>

#include "dense_mapper/common/dense_config.h"
#include "dense_mapper/common/depth_frame.h"
#include "dense_mapper/common/rigid.h"

namespace vslam
{
namespace dense
{

/// Cell state of one keyframe's local grid.
enum class LocalCell : int8_t
{
  kUnknown = 0,
  kFree = 1,
  kGround = 2,
  kObstacle = 3,
};

/// A gravity-aligned (yaw only) 2D patch built from one depth frame. The grid
/// lives in a keyframe-local base frame; the pose is not stored, so a loop
/// closure can re-assemble it without re-raycasting the depth.
struct LocalGrid
{
  int width = 0;
  int height = 0;
  float cell_size = 0.05f;
  /// Lower-left corner of cell (0,0), in the local base frame.
  float origin_x = 0.f;
  float origin_y = 0.f;
  /// Base-frame yaw (world x -> base x) at build time. Assembly uses the
  /// keyframe's current absolute yaw, so this is diagnostic only.
  float yaw = 0.f;
  bool ray_traced = false;
  std::vector<int8_t> cells;

  bool empty() const { return width <= 0 || height <= 0 || cells.empty(); }
  int8_t at(int ix, int iy) const
  {
    if (ix < 0 || iy < 0 || ix >= width || iy >= height)
    {
      return static_cast<int8_t>(LocalCell::kUnknown);
    }
    return cells[static_cast<size_t>(iy) * width + ix];
  }
};

/// Yaw of the gravity-aligned base frame for a world_from_camera rotation.
float BaseYaw(const Eigen::Matrix3d &world_from_camera);

/// Project one depth frame into a local 2D grid. Points below
/// ground_z + min_obstacle_height are ground, points up to
/// ground_z + max_obstacle_height are obstacles, higher points are ignored.
LocalGrid BuildLocalGrid(const DepthFrame &frame, const Rigid &cam_from_world,
                         const DenseConfig &config, double ground_z);

/// Binary <id>.olg persistence. The file is written once per keyframe; pose is
/// stored in the index, not here.
bool WriteLocalGrid(const std::filesystem::path &path, uint32_t image_id, const LocalGrid &grid);
bool ReadLocalGrid(const std::filesystem::path &path, uint32_t *image_id, LocalGrid *grid);

/// Merge `source` into `target`. Known target cells win (freshness); source
/// only fills target-unknown cells. Both grids must use the same cell size.
/// `outside` counts source cells falling outside the target grid.
bool MergeLocalGrid(const LocalGrid &source, const Rigid &source_cam_from_world,
                    LocalGrid *target, const Rigid &target_cam_from_world,
                    size_t *outside = nullptr);

} // namespace dense
} // namespace vslam

#endif
