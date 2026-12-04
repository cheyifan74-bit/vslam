#include "dense_mapper/backend/map_factory.h"

#include <algorithm>
#include <cctype>
#include <string>

#include "dense_mapper/backend/occupancy/occupancy_map.h"
#include "dense_mapper/backend/tsdf/tsdf_map.h"
#include "utils/print.h"

namespace vslam
{
namespace dense
{

namespace
{

std::string Lower(std::string value)
{
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

} // namespace

std::unique_ptr<MapBackend> CreateMapBackend(const DenseConfig &config, FrameStore frame_store,
                                             const std::filesystem::path &map_dir)
{
  const std::string type = Lower(config.map_type);
  if (type.empty() || type == "tsdf")
  {
    return std::make_unique<TsdfMap>(config, std::move(frame_store), map_dir / "dense" / "tsdf");
  }
  if (type == "occupancy2d" || type == "occupancy")
  {
    return std::make_unique<OccupancyMap>(config, std::move(frame_store),
                                          map_dir / "dense" / "occupancy");
  }
  PRINT_WARNING("[DENSE]: unknown dense_map_type '%s', using tsdf\n", config.map_type.c_str());
  return std::make_unique<TsdfMap>(config, std::move(frame_store), map_dir / "dense" / "tsdf");
}

} // namespace dense
} // namespace vslam
