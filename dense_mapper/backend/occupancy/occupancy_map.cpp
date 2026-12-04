#include "dense_mapper/backend/occupancy/occupancy_map.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "dense_mapper/common/dense_types.h"
#include "utils/print.h"

namespace vslam
{
namespace dense
{

namespace
{
constexpr char kIndexMagic[4] = {'O', 'L', 'X', '1'};
constexpr uint32_t kIndexVersion = 1;

template <typename T> void Put(std::ostream &out, const T &value)
{
  out.write(reinterpret_cast<const char *>(&value), sizeof(T));
}

template <typename T> bool Get(std::istream &in, T *value)
{
  return static_cast<bool>(in.read(reinterpret_cast<char *>(value), sizeof(T)));
}
} // namespace

OccupancyMap::OccupancyMap(const DenseConfig &config, FrameStore frame_store,
                           std::filesystem::path map_dir)
    : config_(config), frame_store_(std::move(frame_store)), map_dir_(std::move(map_dir)),
      grid_(config), ground_z_(config.occ_ground_z), ground_ready_(!config.occ_auto_ground)
{
}

Eigen::Vector2d OccupancyMap::cameraXy(const Rigid &cam_from_world) const
{
  const Rigid world_from_cam = cam_from_world.inverse();
  return Eigen::Vector2d(world_from_cam.t.x(), world_from_cam.t.y());
}

float OccupancyMap::cameraYaw(const Rigid &cam_from_world) const
{
  const Rigid world_from_cam = cam_from_world.inverse();
  return BaseYaw(world_from_cam.q.toRotationMatrix());
}

double OccupancyMap::estimateGround(const DepthFrame &frame, const Rigid &cam_from_world) const
{
  if (!config_.occ_auto_ground || !frame.resident() || frame.width <= 0 || frame.height <= 0 ||
      frame.fx <= 0.f || frame.fy <= 0.f)
  {
    return ground_z_;
  }
  const Rigid world_from_cam = cam_from_world.inverse();
  const Eigen::Matrix3d R_world_cam = world_from_cam.q.toRotationMatrix();
  const Eigen::Vector3d camera = world_from_cam.t;
  const int stride = std::max(4, config_.occ_pixel_stride * 4);
  std::vector<float> zs;
  zs.reserve(static_cast<size_t>(frame.width) * frame.height / (stride * stride));
  for (int v = 0; v < frame.height; v += stride)
  {
    for (int u = 0; u < frame.width; u += stride)
    {
      const size_t i = static_cast<size_t>(v) * frame.width + u;
      const uint16_t depth_mm = frame.depth_mm[i];
      if (depth_mm == 0)
      {
        continue;
      }
      const double z = depth_mm * 0.001;
      if (z < config_.occ_range_min_m || z > config_.occ_range_max_m)
      {
        continue;
      }
      const Eigen::Vector3d p_cam((u - frame.cx) * z / frame.fx,
                                  (v - frame.cy) * z / frame.fy, z);
      const double world_z = (R_world_cam * p_cam + camera).z();
      if (world_z < camera.z() - 0.1)
      {
        zs.push_back(static_cast<float>(world_z));
      }
    }
  }
  if (zs.size() < 50)
  {
    return ground_z_;
  }
  const size_t k = static_cast<size_t>(0.05 * static_cast<double>(zs.size()));
  std::nth_element(zs.begin(), zs.begin() + k, zs.end());
  const double candidate = zs[k];
  if (!std::isfinite(candidate) || candidate > camera.z() - 0.1)
  {
    return ground_z_;
  }
  return candidate;
}

void OccupancyMap::rebuildGrid()
{
  grid_.clear();
  applied_poses_.clear();
  for (const auto &item : local_grids_)
  {
    const auto frame = frames_.find(item.first);
    if (frame == frames_.end() || item.second.empty())
    {
      continue;
    }
    const Rigid pose = frame->second.pose();
    grid_.add(item.second, cameraXy(pose), cameraYaw(pose));
    applied_poses_[item.first] = pose;
  }
}

std::filesystem::path OccupancyMap::localPath(uint32_t image_id) const
{
  return map_dir_ / "local" / (std::to_string(image_id) + ".olg");
}

std::filesystem::path OccupancyMap::indexPath() const { return map_dir_ / "index.bin"; }

std::filesystem::path OccupancyMap::globalPath() const { return map_dir_ / "global.bin"; }

bool OccupancyMap::writeIndex(uint64_t generation)
{
  std::error_code ec;
  std::filesystem::create_directories(map_dir_ / "local", ec);
  if (ec)
  {
    PRINT_WARNING("[DENSE]: cannot create occupancy local dir: %s\n", ec.message().c_str());
    return false;
  }
  std::vector<uint32_t> ids;
  ids.reserve(local_grids_.size());
  for (const auto &item : local_grids_)
  {
    ids.push_back(item.first);
  }
  std::sort(ids.begin(), ids.end());

  std::vector<IndexEntry> entries;
  entries.reserve(ids.size());
  for (const uint32_t id : ids)
  {
    const auto frame = frames_.find(id);
    const auto local = local_grids_.find(id);
    if (frame == frames_.end() || local == local_grids_.end() || local->second.empty())
    {
      continue;
    }
    const std::filesystem::path path = localPath(id);
    if (!std::filesystem::exists(path) && !WriteLocalGrid(path, id, local->second))
    {
      PRINT_WARNING("[DENSE]: cannot write local grid %s\n", path.c_str());
      return false;
    }
    IndexEntry entry;
    entry.image_id = id;
    entry.pose = frame->second.pose();
    entry.width = static_cast<uint32_t>(local->second.width);
    entry.height = static_cast<uint32_t>(local->second.height);
    entry.cell_size = local->second.cell_size;
    entry.origin_x = local->second.origin_x;
    entry.origin_y = local->second.origin_y;
    entry.yaw = local->second.yaw;
    entry.ray_traced = local->second.ray_traced;
    entries.push_back(entry);
  }

  const std::filesystem::path tmp = indexPath().string() + ".tmp";
  std::ofstream out(tmp, std::ios::binary);
  if (!out)
  {
    return false;
  }
  out.write(kIndexMagic, 4);
  Put(out, kIndexVersion);
  Put(out, generation);
  Put(out, static_cast<float>(std::max(0.02, config_.occ_cell_size_m)));
  Put(out, static_cast<uint32_t>(entries.size()));
  for (const IndexEntry &entry : entries)
  {
    Put(out, entry.image_id);
    Put(out, entry.pose.q.x());
    Put(out, entry.pose.q.y());
    Put(out, entry.pose.q.z());
    Put(out, entry.pose.q.w());
    Put(out, entry.pose.t.x());
    Put(out, entry.pose.t.y());
    Put(out, entry.pose.t.z());
    Put(out, entry.width);
    Put(out, entry.height);
    Put(out, entry.cell_size);
    Put(out, entry.origin_x);
    Put(out, entry.origin_y);
    Put(out, entry.yaw);
    const uint8_t ray = entry.ray_traced ? 1 : 0;
    Put(out, ray);
  }
  if (!out)
  {
    return false;
  }
  out.close();
  std::filesystem::rename(tmp, indexPath(), ec);
  return !ec;
}

bool OccupancyMap::readIndex(uint64_t *generation, std::vector<IndexEntry> *entries)
{
  if (generation == nullptr || entries == nullptr)
  {
    return false;
  }
  std::ifstream in(indexPath(), std::ios::binary);
  if (!in)
  {
    return false;
  }
  char magic[4];
  if (!in.read(magic, 4) || std::memcmp(magic, kIndexMagic, 4) != 0)
  {
    return false;
  }
  uint32_t version = 0;
  uint64_t gen = 0;
  float cell_size = 0.f;
  uint32_t count = 0;
  if (!Get(in, &version) || version != kIndexVersion || !Get(in, &gen) ||
      !Get(in, &cell_size) || !Get(in, &count) || count > 1000000u)
  {
    return false;
  }
  const double expected = std::max(0.02, config_.occ_cell_size_m);
  if (std::abs(static_cast<double>(cell_size) - expected) > 1e-4)
  {
    PRINT_WARNING("[DENSE]: occupancy index cell size %.3f != config %.3f\n", cell_size,
                  expected);
    return false;
  }
  std::vector<IndexEntry> loaded;
  loaded.reserve(count);
  for (uint32_t i = 0; i < count; ++i)
  {
    IndexEntry entry;
    double qx = 0, qy = 0, qz = 0, qw = 0;
    double tx = 0, ty = 0, tz = 0;
    uint8_t ray = 0;
    if (!Get(in, &entry.image_id) || !Get(in, &qx) || !Get(in, &qy) || !Get(in, &qz) ||
        !Get(in, &qw) || !Get(in, &tx) || !Get(in, &ty) || !Get(in, &tz) ||
        !Get(in, &entry.width) || !Get(in, &entry.height) || !Get(in, &entry.cell_size) ||
        !Get(in, &entry.origin_x) || !Get(in, &entry.origin_y) || !Get(in, &entry.yaw) ||
        !Get(in, &ray))
    {
      return false;
    }
    entry.pose.q = Eigen::Quaterniond(qw, qx, qy, qz).normalized();
    entry.pose.t = Eigen::Vector3d(tx, ty, tz);
    entry.ray_traced = ray != 0;
    loaded.push_back(entry);
  }
  *generation = gen;
  *entries = std::move(loaded);
  return true;
}

bool OccupancyMap::scanLocalGrids(std::vector<IndexEntry> *entries)
{
  if (entries == nullptr)
  {
    return false;
  }
  entries->clear();
  std::error_code ec;
  if (!std::filesystem::exists(map_dir_ / "local", ec))
  {
    return true;
  }
  const double expected = std::max(0.02, config_.occ_cell_size_m);
  for (const auto &item : std::filesystem::directory_iterator(map_dir_ / "local", ec))
  {
    if (ec || item.path().extension() != ".olg")
    {
      continue;
    }
    uint32_t id = 0;
    LocalGrid local;
    if (!ReadLocalGrid(item.path(), &id, &local) || local.empty() ||
        std::abs(static_cast<double>(local.cell_size) - expected) > 1e-4)
    {
      continue;
    }
    DepthFrame header;
    if (!frame_store_.read(frame_store_.path(id), &header, false))
    {
      continue;
    }
    IndexEntry entry;
    entry.image_id = id;
    entry.pose = header.pose();
    entry.width = static_cast<uint32_t>(local.width);
    entry.height = static_cast<uint32_t>(local.height);
    entry.cell_size = local.cell_size;
    entry.origin_x = local.origin_x;
    entry.origin_y = local.origin_y;
    entry.yaw = local.yaw;
    entry.ray_traced = local.ray_traced;
    entries->push_back(entry);
  }
  std::sort(entries->begin(), entries->end(),
            [](const IndexEntry &a, const IndexEntry &b) { return a.image_id < b.image_id; });
  return true;
}

bool OccupancyMap::loadSavedMap()
{
  if (!config_.occ_use_saved_map)
  {
    PRINT_INFO("[DENSE]: occupancy use_saved_map=false, starting empty\n");
    return true;
  }
  std::vector<IndexEntry> entries;
  uint64_t generation = 0;
  bool indexed = readIndex(&generation, &entries);
  if (!indexed)
  {
    PRINT_WARNING("[DENSE]: occupancy index missing/damaged, scanning local grids\n");
    scanLocalGrids(&entries);
    generation = 0;
  }

  uint64_t global_generation = 0;
  bool restored = grid_.readBinary(globalPath(), &global_generation);
  if (restored && generation != 0 && global_generation != generation)
  {
    PRINT_WARNING("[DENSE]: occupancy global snapshot generation %llu != index %llu, rebuilding\n",
                  static_cast<unsigned long long>(global_generation),
                  static_cast<unsigned long long>(generation));
    restored = false;
  }
  // No index but local grids were found: the local grids are the safer source.
  if (restored && generation == 0 && !entries.empty())
  {
    restored = false;
  }

  bool missing_local = false;
  for (const IndexEntry &entry : entries)
  {
    uint32_t id = 0;
    LocalGrid local;
    if (!ReadLocalGrid(localPath(entry.image_id), &id, &local) || id != entry.image_id ||
        local.empty())
    {
      PRINT_WARNING("[DENSE]: cannot load local grid %u, skipping\n", entry.image_id);
      missing_local = true;
      continue;
    }
    Rigid pose = entry.pose;
    // If the global counts are restored, they were saved with the index poses.
    // Use DFR2's newer pose only when we are going to rebuild from local grids.
    if (!restored)
    {
      DepthFrame header;
      if (frame_store_.read(frame_store_.path(id), &header, false))
      {
        pose = header.pose();
      }
    }
    DepthFrame frame;
    frame.image_id = id;
    frame.q = pose.q;
    frame.t = pose.t;
    frame.width = local.width;
    frame.height = local.height;
    frames_[id] = std::move(frame);
    local_grids_[id] = std::move(local);
    if (restored)
    {
      applied_poses_[id] = pose;
    }
  }
  if (restored && missing_local)
  {
    PRINT_WARNING("[DENSE]: occupancy global snapshot references missing local grids, rebuilding\n");
    restored = false;
  }
  if (!restored)
  {
    rebuildGrid();
  }
  generation_ = generation;
  dirty_ = false;
  if (!grid_.empty())
  {
    publish();
  }
  PRINT_INFO("[DENSE]: restored occupancy map: %zu local grid(s), %s\n", local_grids_.size(),
             restored ? "global snapshot" : "rebuilt from local grids");
  return true;
}

bool OccupancyMap::saveMap()
{
  std::error_code ec;
  std::filesystem::create_directories(map_dir_, ec);
  if (ec)
  {
    PRINT_WARNING("[DENSE]: cannot create occupancy dir %s: %s\n", map_dir_.c_str(),
                  ec.message().c_str());
    return false;
  }
  const uint64_t next_generation = generation_ + 1;
  if (!writeIndex(next_generation))
  {
    return false;
  }
  if (!grid_.empty() && !grid_.writeBinary(globalPath(), next_generation))
  {
    return false;
  }
  auto grid = grid_.snapshot();
  if (!grid || grid->data.empty())
  {
    return false;
  }

  size_t occupied = 0;
  size_t free = 0;
  size_t unknown = 0;
  for (const int8_t value : grid->data)
  {
    if (value == 100)
    {
      ++occupied;
    }
    else if (value == 0)
    {
      ++free;
    }
    else
    {
      ++unknown;
    }
  }

  // Nav2 map_server PGM: black occupied, white free, gray unknown. Rows are
  // top-down while OccupancyGrid is bottom-up.
  const std::filesystem::path pgm_path = map_dir_ / "map.pgm";
  const std::filesystem::path pgm_tmp = map_dir_ / "map.pgm.tmp";
  {
    std::ofstream out(pgm_tmp, std::ios::binary);
    if (!out)
    {
      PRINT_WARNING("[DENSE]: cannot write %s\n", pgm_tmp.c_str());
      return false;
    }
    out << "P5\n" << grid->width << " " << grid->height << "\n255\n";
    for (int y = grid->height - 1; y >= 0; --y)
    {
      for (int x = 0; x < grid->width; ++x)
      {
        const int8_t value = grid->data[static_cast<size_t>(y) * grid->width + x];
        const unsigned char pixel = value == 100 ? 0 : (value == 0 ? 254 : 205);
        out.put(static_cast<char>(pixel));
      }
    }
    if (!out)
    {
      PRINT_WARNING("[DENSE]: failed writing %s\n", pgm_tmp.c_str());
      return false;
    }
  }
  std::filesystem::rename(pgm_tmp, pgm_path, ec);
  if (ec)
  {
    PRINT_WARNING("[DENSE]: cannot replace %s: %s\n", pgm_path.c_str(), ec.message().c_str());
    return false;
  }

  const std::filesystem::path yaml_path = map_dir_ / "map.yaml";
  const std::filesystem::path yaml_tmp = map_dir_ / "map.yaml.tmp";
  {
    std::ofstream out(yaml_tmp);
    if (!out)
    {
      return false;
    }
    out << "image: map.pgm\n"
        << "mode: trinary\n"
        << "resolution: " << std::fixed << std::setprecision(6) << grid->resolution << "\n"
        << "origin: [" << grid->origin_x << ", " << grid->origin_y << ", 0.0]\n"
        << "negate: 0\n"
        << "occupied_thresh: 0.65\n"
        << "free_thresh: 0.196\n";
    if (!out)
    {
      return false;
    }
  }
  std::filesystem::rename(yaml_tmp, yaml_path, ec);
  if (ec)
  {
    PRINT_WARNING("[DENSE]: cannot replace %s: %s\n", yaml_path.c_str(), ec.message().c_str());
    return false;
  }

  char stamp[32] = {0};
  const std::time_t now = std::time(nullptr);
  std::strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));

  std::ostringstream json;
  json << "{\n"
       << "  \"version\": 1,\n"
       << "  \"source\": \"dense_mapper/occupancy2d\",\n"
       << "  \"frame_id\": \"" << grid->frame_id << "\",\n"
       << "  \"saved_at\": \"" << stamp << "\",\n"
       << "  \"generation\": " << next_generation << ",\n"
       << "  \"revision\": " << grid->revision << ",\n"
       << "  \"width\": " << grid->width << ",\n"
       << "  \"height\": " << grid->height << ",\n"
       << "  \"resolution\": " << std::fixed << std::setprecision(6) << grid->resolution
       << ",\n"
       << "  \"origin\": [" << grid->origin_x << ", " << grid->origin_y << ", 0.0],\n"
       << "  \"stats\": {\"occupied\": " << occupied << ", \"free\": " << free
       << ", \"unknown\": " << unknown << "},\n"
       << "  \"config\": {\n"
       << "    \"cell_size_m\": " << config_.occ_cell_size_m << ",\n"
       << "    \"range_min_m\": " << config_.occ_range_min_m << ",\n"
       << "    \"range_max_m\": " << config_.occ_range_max_m << ",\n"
       << "    \"ray_tracing\": " << (config_.occ_ray_tracing ? "true" : "false") << ",\n"
       << "    \"auto_ground\": " << (config_.occ_auto_ground ? "true" : "false") << ",\n"
       << "    \"ground_z\": " << ground_z_ << ",\n"
       << "    \"min_obstacle_height_m\": " << config_.occ_min_obstacle_height_m << ",\n"
       << "    \"max_obstacle_height_m\": " << config_.occ_max_obstacle_height_m << "\n"
       << "  }\n"
       << "}\n";
  const std::filesystem::path json_path = map_dir_ / "map.json";
  const std::filesystem::path json_tmp = map_dir_ / "map.json.tmp";
  {
    std::ofstream out(json_tmp);
    if (!out)
    {
      return false;
    }
    out << json.str();
    if (!out)
    {
      return false;
    }
  }
  std::filesystem::rename(json_tmp, json_path, ec);
  if (ec)
  {
    PRINT_WARNING("[DENSE]: cannot replace %s: %s\n", json_path.c_str(), ec.message().c_str());
    return false;
  }

  generation_ = next_generation;
  last_save_ = Clock::now();
  dirty_ = false;
  PRINT_INFO("[DENSE]: saved occupancy map %s (%dx%d occ=%zu free=%zu unknown=%zu, gen=%llu)\n",
             map_dir_.c_str(), grid->width, grid->height, occupied, free, unknown,
             static_cast<unsigned long long>(generation_));
  return true;
}

void OccupancyMap::publish()
{
  if (!callback_ || grid_.empty())
  {
    return;
  }
  auto snapshot = grid_.snapshot();
  if (!snapshot)
  {
    return;
  }
  auto update = std::make_shared<DenseUpdate>();
  update->grid = std::move(snapshot);
  callback_(std::move(update));
  last_publish_ = Clock::now();
}

bool OccupancyMap::mergeRemoved(uint32_t old_id, uint32_t anchor_id)
{
  if (old_id == anchor_id)
  {
    return false;
  }
  const auto old_local = local_grids_.find(old_id);
  const auto old_frame = frames_.find(old_id);
  const auto anchor_local = local_grids_.find(anchor_id);
  const auto anchor_frame = frames_.find(anchor_id);
  if (old_local == local_grids_.end() || old_frame == frames_.end() ||
      anchor_local == local_grids_.end() || anchor_frame == frames_.end())
  {
    return false;
  }
  LocalGrid merged = anchor_local->second;
  size_t outside = 0;
  if (!MergeLocalGrid(old_local->second, old_frame->second.pose(), &merged,
                      anchor_frame->second.pose(), &outside))
  {
    return false;
  }

  // Withdraw the old contributions before replacing them with the merged grid.
  const auto old_applied = applied_poses_.find(old_id);
  if (old_applied != applied_poses_.end())
  {
    grid_.remove(old_local->second, cameraXy(old_applied->second),
                 cameraYaw(old_applied->second));
  }
  const auto anchor_applied = applied_poses_.find(anchor_id);
  if (anchor_applied != applied_poses_.end())
  {
    grid_.remove(anchor_local->second, cameraXy(anchor_applied->second),
                 cameraYaw(anchor_applied->second));
  }
  anchor_local->second = std::move(merged);
  const Rigid anchor_pose = anchor_frame->second.pose();
  grid_.add(anchor_local->second, cameraXy(anchor_pose), cameraYaw(anchor_pose));
  applied_poses_[anchor_id] = anchor_pose;

  if (!WriteLocalGrid(localPath(anchor_id), anchor_id, anchor_local->second))
  {
    PRINT_WARNING("[DENSE]: cannot rewrite merged local grid %u\n", anchor_id);
  }
  if (outside > 0)
  {
    PRINT_WARNING("[DENSE]: merged local grid %u into %u, %zu cell(s) fell outside the anchor\n",
                  old_id, anchor_id, outside);
  }
  local_grids_.erase(old_id);
  frames_.erase(old_id);
  applied_poses_.erase(old_id);
  std::error_code ec;
  std::filesystem::remove(localPath(old_id), ec);
  frame_store_.remove(old_id);
  pending_merges_.erase(old_id);
  // If another removed grid was waiting for this node as its anchor, move it
  // to the new anchor so the merge chain stays connected.
  for (auto &item : pending_merges_)
  {
    if (item.second == old_id)
    {
      item.second = anchor_id;
    }
  }
  return true;
}

ApplyStats OccupancyMap::apply(MapJob job, bool idle, bool stopping)
{
  (void)idle;
  ApplyStats stats;
  const auto start = Clock::now();
  bool changed = false;

  for (const auto &item : job.pose_updates)
  {
    const auto frame = frames_.find(item.first);
    if (frame == frames_.end())
    {
      continue;
    }
    DepthFrame &entry = frame->second;
    if (!Moved(item.second, entry.pose(), config_.pose_update_trans_m,
               config_.pose_update_rot_deg))
    {
      continue;
    }
    const auto local = local_grids_.find(item.first);
    const auto applied = applied_poses_.find(item.first);
    if (local != local_grids_.end() && applied != applied_poses_.end())
    {
      grid_.remove(local->second, cameraXy(applied->second), cameraYaw(applied->second));
    }
    entry.q = item.second.q;
    entry.t = item.second.t;
    // DFR2 is the pose source of truth shared with the semantic/3D readers.
    frame_store_.writePose(entry);
    if (local != local_grids_.end())
    {
      const Rigid pose = entry.pose();
      grid_.add(local->second, cameraXy(pose), cameraYaw(pose));
      applied_poses_[item.first] = pose;
    }
    changed = true;
  }

  if (job.depth)
  {
    const uint32_t id = job.depth->image_id;
    const auto old_local = local_grids_.find(id);
    const auto old_applied = applied_poses_.find(id);
    if (old_local != local_grids_.end() && old_applied != applied_poses_.end())
    {
      grid_.remove(old_local->second, cameraXy(old_applied->second),
                   cameraYaw(old_applied->second));
      changed = true;
    }
    local_grids_.erase(id);
    applied_poses_.erase(id);

    DepthFrame &frame = frames_[id] = std::move(*job.depth);
    const double candidate = estimateGround(frame, frame.pose());
    if (config_.occ_auto_ground)
    {
      if (!ground_ready_)
      {
        ground_z_ = candidate;
        ground_ready_ = true;
      }
      else if (std::abs(candidate - ground_z_) > 0.5)
      {
        ground_z_ = candidate;
      }
      else
      {
        ground_z_ = 0.9 * ground_z_ + 0.1 * candidate;
      }
    }
    LocalGrid local = BuildLocalGrid(frame, frame.pose(), config_, ground_z_);
    frame.releasePixels();
    if (!local.empty())
    {
      local_grids_[id] = std::move(local);
      if (!WriteLocalGrid(localPath(id), id, local_grids_[id]))
      {
        PRINT_WARNING("[DENSE]: cannot write local grid %u, will retry on save\n", id);
      }
      const Rigid pose = frame.pose();
      grid_.add(local_grids_[id], cameraXy(pose), cameraYaw(pose));
      applied_poses_[id] = pose;
      changed = true;
    }
    ++stats.fused;
  }

  // Grids that were waiting for an anchor that has just been built.
  for (auto it = pending_merges_.begin(); it != pending_merges_.end();)
  {
    if (local_grids_.count(it->first) == 0 || frames_.count(it->first) == 0)
    {
      it = pending_merges_.erase(it);
      continue;
    }
    if (local_grids_.count(it->second) == 0 || frames_.count(it->second) == 0)
    {
      ++it;
      continue;
    }
    const uint32_t old_id = it->first;
    const uint32_t anchor_id = it->second;
    ++it;  // mergeRemoved erases old_id, so advance first.
    if (mergeRemoved(old_id, anchor_id))
    {
      changed = true;
    }
  }

  const std::unordered_set<uint32_t> redundant(job.redundant_ids.begin(), job.redundant_ids.end());
  std::unordered_map<uint32_t, uint32_t> anchors;
  anchors.reserve(job.replaced_by.size());
  for (const auto &item : job.replaced_by)
  {
    anchors[item.first] = item.second;
  }
  for (const uint32_t id : job.removed_ids)
  {
    const auto local = local_grids_.find(id);
    const auto anchor = anchors.find(id);
    const bool mergeable = local != local_grids_.end() && anchor != anchors.end() &&
                           anchor->second != 0 && anchor->second != id &&
                           !config_.rebuild_redundant_removals && redundant.count(id) != 0;
    if (mergeable)
    {
      if (mergeRemoved(id, anchor->second))
      {
        changed = true;
        ++stats.retired;
        continue;
      }
      // The anchor's depth may still be in the inference queue. Retain the old
      // grid and retry when the anchor's LocalGrid exists.
      pending_merges_[id] = anchor->second;
      ++stats.retired;
      continue;
    }

    const auto applied = applied_poses_.find(id);
    if (local != local_grids_.end() && applied != applied_poses_.end())
    {
      grid_.remove(local->second, cameraXy(applied->second), cameraYaw(applied->second));
      changed = true;
    }
    local_grids_.erase(id);
    applied_poses_.erase(id);
    frames_.erase(id);
    pending_merges_.erase(id);
    std::error_code ec;
    std::filesystem::remove(localPath(id), ec);
    frame_store_.remove(id);
    ++stats.retired;
  }
  stats.fuse_ms = MsSince(start);
  stats.rebuild_ms = 0.0;
  if (changed)
  {
    dirty_ = true;
  }

  const auto publish_start = Clock::now();
  const double elapsed = std::chrono::duration<double>(Clock::now() - last_publish_).count();
  if (!stopping && config_.occ_publish_period_s >= 0.0 &&
      (changed || elapsed >= config_.occ_publish_period_s))
  {
    publish();
  }
  const double save_elapsed = std::chrono::duration<double>(Clock::now() - last_save_).count();
  if (!stopping && config_.occ_save_period_s > 0.0 && dirty_ &&
      save_elapsed >= config_.occ_save_period_s)
  {
    saveMap();
  }
  stats.publish_ms = MsSince(publish_start);
  return stats;
}

void OccupancyMap::onIdle()
{
  const double elapsed = std::chrono::duration<double>(Clock::now() - last_publish_).count();
  if (config_.occ_publish_period_s >= 0.0 && elapsed >= config_.occ_publish_period_s)
  {
    publish();
  }
  const double save_elapsed = std::chrono::duration<double>(Clock::now() - last_save_).count();
  if (config_.occ_save_period_s > 0.0 && dirty_ && save_elapsed >= config_.occ_save_period_s)
  {
    saveMap();
  }
}

void OccupancyMap::load(const std::function<bool()> &stopping)
{
  (void)stopping;
  PRINT_INFO("[DENSE]: occupancy backend online, map dir %s\n", map_dir_.c_str());
  loadSavedMap();
}

void OccupancyMap::shutdown()
{
  saveMap();
  publish();
}

} // namespace dense
} // namespace vslam
