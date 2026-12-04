#ifndef VSLAM_DENSE_MAPPER_MAP_BACKEND_H
#define VSLAM_DENSE_MAPPER_MAP_BACKEND_H

#include <cstdint>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "dense_mapper/common/dense_config.h"
#include "dense_mapper/common/map_update.h"
#include "dense_mapper/common/depth_frame.h"
#include "dense_mapper/common/rigid.h"

namespace vslam
{
namespace dense
{

/// Map changes of one keyframe job, with poses already in the rectified camera.
struct MapJob
{
  std::vector<uint32_t> removed_ids;
  /// The subset of removed_ids dropped only for redundancy.
  std::vector<uint32_t> redundant_ids;
  /// (removed_id, kept_anchor_id) for grid replacements. The occupancy
  /// backend merges the removed LocalGrid into the kept one.
  std::vector<std::pair<uint32_t, uint32_t>> replaced_by;
  /// cam_from_world of the rectified camera.
  std::vector<std::pair<uint32_t, Rigid>> pose_updates;
  std::unique_ptr<DepthFrame> depth;
};

struct ApplyStats
{
  int fused = 0;
  double fuse_ms = 0.0;
  double rebuild_ms = 0.0;
  double publish_ms = 0.0;
  int retired = 0;
  size_t moved_submaps = 0;
  size_t pending = 0;
};

/// A map representation fed by keyframe depth. The orchestrator (DenseMapper)
/// only speaks this interface, so a new representation (TSDF, occupancy grid,
/// ...) is added as a backend plus a factory entry, not by touching the threads.
class MapBackend
{
public:
  virtual ~MapBackend() = default;

  virtual void setUpdateCallback(DenseUpdateCallback callback) = 0;

  /// Restores the stored map and re-fuses what it does not hold. stopping()
  /// interrupts the re-fusion.
  virtual void load(const std::function<bool()> &stopping) = 0;

  /// Applies removals, pose updates and the new depth, fuses delayed frames
  /// and, unless stopping, advances rebuilds, publishes and saves.
  virtual ApplyStats apply(MapJob job, bool idle, bool stopping) = 0;

  /// No job waiting: continues background work and flushes delayed frames.
  virtual void onIdle() = 0;

  /// A rebuild or other background pass is running or waiting.
  virtual bool busy() const = 0;

  /// Writes pending frames with their refined pose and saves the map.
  virtual void shutdown() = 0;
};

} // namespace dense
} // namespace vslam

#endif
