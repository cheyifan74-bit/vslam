#ifndef VSLAM_DENSE_MAPPER_OCCUPANCY_MAP_H
#define VSLAM_DENSE_MAPPER_OCCUPANCY_MAP_H

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>

#include "dense_mapper/backend/map_backend.h"
#include "dense_mapper/backend/occupancy/local_grid.h"
#include "dense_mapper/backend/occupancy/occupancy_grid.h"
#include "dense_mapper/common/dense_config.h"
#include "dense_mapper/common/dense_types.h"
#include "dense_mapper/common/depth_frame.h"
#include "dense_mapper/common/frame_store.h"
#include "dense_mapper/common/map_update.h"
#include "dense_mapper/common/rigid.h"

namespace vslam
{
namespace dense
{

/// Online 2D occupancy backend. Each keyframe depth frame becomes a local grid
/// in a gravity-aligned keyframe frame; a global grid is assembled from the
/// local grids. Pose updates only reassemble the cached grids; depth is not
/// re-raycast.
class OccupancyMap final : public MapBackend
{
public:
  OccupancyMap(const DenseConfig &config, FrameStore frame_store,
               std::filesystem::path map_dir);

  void setUpdateCallback(DenseUpdateCallback callback) override
  {
    callback_ = std::move(callback);
  }

  void load(const std::function<bool()> &stopping) override;
  ApplyStats apply(MapJob job, bool idle, bool stopping) override;
  void onIdle() override;
  bool busy() const override { return false; }
  void shutdown() override;

private:
  struct IndexEntry
  {
    uint32_t image_id = 0;
    Rigid pose;
    uint32_t width = 0;
    uint32_t height = 0;
    float cell_size = 0.f;
    float origin_x = 0.f;
    float origin_y = 0.f;
    float yaw = 0.f;
    bool ray_traced = false;
  };

  void rebuildGrid();
  void publish();
  bool saveMap();
  bool mergeRemoved(uint32_t old_id, uint32_t anchor_id);
  bool writeIndex(uint64_t generation);
  bool readIndex(uint64_t *generation, std::vector<IndexEntry> *entries);
  bool scanLocalGrids(std::vector<IndexEntry> *entries);
  bool loadSavedMap();
  std::filesystem::path localPath(uint32_t image_id) const;
  std::filesystem::path indexPath() const;
  std::filesystem::path globalPath() const;
  double estimateGround(const DepthFrame &frame, const Rigid &cam_from_world) const;
  Eigen::Vector2d cameraXy(const Rigid &cam_from_world) const;
  float cameraYaw(const Rigid &cam_from_world) const;

  const DenseConfig config_;
  const FrameStore frame_store_;
  const std::filesystem::path map_dir_;
  DenseUpdateCallback callback_;

  std::unordered_map<uint32_t, DepthFrame> frames_;
  std::unordered_map<uint32_t, LocalGrid> local_grids_;
  /// Pose used when the LocalGrid was last added to the global counts.
  std::unordered_map<uint32_t, Rigid> applied_poses_;
  /// Removed ids waiting for their anchor's LocalGrid to be built.
  std::unordered_map<uint32_t, uint32_t> pending_merges_;
  OccupancyGrid grid_;

  double ground_z_ = 0.0;
  bool ground_ready_ = false;
  Clock::time_point last_publish_ = Clock::now();
  Clock::time_point last_save_ = Clock::now();
  uint64_t generation_ = 0;
  bool dirty_ = false;
};

} // namespace dense
} // namespace vslam

#endif
