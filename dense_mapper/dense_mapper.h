#ifndef VSLAM_DENSE_MAPPER_DENSE_MAPPER_H
#define VSLAM_DENSE_MAPPER_DENSE_MAPPER_H

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "dense_mapper/common/dense_config.h"
#include "dense_mapper/common/map_update.h"
#include "dense_mapper/common/rigid.h"

namespace vslam
{

struct CameraParams;

/// Consumes registered stereo keyframes and fuses them into a map backend
/// (TSDF submaps by default, see DenseConfig::map_type). submit() only
/// enqueues. Rectification and S²M² run on the inference thread, fusion and
/// rebuilds on the fusion thread, so the GPU and CPU stages overlap.
class DenseMapper
{
public:
  /// Called on the fusion thread; the receiver should only keep the pointer.
  using CloudCallback = DenseUpdateCallback;

  DenseMapper(DenseConfig config, std::vector<CameraParams> cameras, std::string map_dir);
  ~DenseMapper();

  DenseMapper(const DenseMapper &) = delete;
  DenseMapper &operator=(const DenseMapper &) = delete;

  void setCloudCallback(CloudCallback callback);
  void start();
  void stop();

  /// Image ids whose current poses should be passed as pose_updates.
  std::vector<uint32_t> trackedIds() const;

  /// Copies the keyframe and returns. Rectification and S²M² run on the dense
  /// thread, so the next keyframe is not blocked on the forward pass.
  /// redundant_ids: the subset of removed_ids dropped only for redundancy.
  /// replaced_by: (removed_id, kept_anchor_id) for grid replacements.
  /// pose_updates: current poses of any known keyframes (loop corrections and trackedIds()).
  /// Poses are cam_from_world of the (unrectified) left camera.
  void submit(uint32_t image_id, bool registered, const cv::Mat &left, const cv::Mat &right,
              const dense::Rigid &cam_from_world,
              const std::vector<uint32_t> &removed_ids,
              const std::vector<uint32_t> &redundant_ids,
              const std::vector<std::pair<uint32_t, uint32_t>> &replaced_by,
              const std::vector<std::pair<uint32_t, dense::Rigid>> &pose_updates);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace vslam

#endif
