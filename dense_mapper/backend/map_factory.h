#ifndef VSLAM_DENSE_MAPPER_MAP_FACTORY_H
#define VSLAM_DENSE_MAPPER_MAP_FACTORY_H

#include <filesystem>
#include <memory>

#include "dense_mapper/common/dense_config.h"
#include "dense_mapper/common/frame_store.h"
#include "dense_mapper/backend/map_backend.h"

namespace vslam
{
namespace dense
{

/// Builds the backend named by DenseConfig::map_type. Unknown names fall back
/// to TSDF with a warning, so a typo never disables dense mapping.
std::unique_ptr<MapBackend> CreateMapBackend(const DenseConfig &config, FrameStore frame_store,
                                             const std::filesystem::path &map_dir);

} // namespace dense
} // namespace vslam

#endif
