#ifndef VSLAM_DENSE_MAPPER_TSDF_FRAME_H
#define VSLAM_DENSE_MAPPER_TSDF_FRAME_H

#include <cstdint>
#include <utility>

#include "dense_mapper/backend/tsdf/tsdf_types.h"
#include "dense_mapper/common/depth_frame.h"
#include "dense_mapper/common/rigid.h"

namespace vslam
{
namespace dense
{

/// Fusion state of one keyframe in the TSDF map. Kept outside DepthFrame so
/// the common frame type carries no map-representation state.
struct TsdfFrameState
{
  /// False while the frame waits for integrate_delay_frames newer keyframes.
  bool integrated = false;
  uint32_t submap = 0;
  /// cam_from_submap the frame was last fused with.
  Rigid fused;
  BlockSet blocks;
};

/// A depth frame with its TSDF fusion state. The frame part is the common
/// DepthFrame, so frame stores and depth consumers stay representation-free.
struct TsdfFrame : DepthFrame
{
  TsdfFrame() = default;
  explicit TsdfFrame(DepthFrame depth) : DepthFrame(std::move(depth)) {}

  TsdfFrameState state;
};

} // namespace dense
} // namespace vslam

#endif
