#include "dense_mapper/backend/occupancy/local_grid.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <system_error>
#include <vector>

namespace vslam
{
namespace dense
{

namespace
{

constexpr char kLocalGridMagic[4] = {'O', 'L', 'G', '1'};
constexpr uint32_t kLocalGridVersion = 1;
constexpr size_t kMaxLocalCells = 50u * 1000u * 1000u;

template <typename T> void Put(std::ostream &out, const T &value)
{
  out.write(reinterpret_cast<const char *>(&value), sizeof(T));
}

template <typename T> bool Get(std::istream &in, T *value)
{
  return static_cast<bool>(in.read(reinterpret_cast<char *>(value), sizeof(T)));
}

struct Endpoint
{
  int x = 0;
  int y = 0;
  int8_t state = 0;
};

void RayCast(std::vector<int8_t> &cells, int width, int height, int x0, int y0, int x1,
             int y1, int8_t endpoint_state)
{
  int x = x0;
  int y = y0;
  const int dx = std::abs(x1 - x0);
  const int sx = x0 < x1 ? 1 : -1;
  const int dy = -std::abs(y1 - y0);
  const int sy = y0 < y1 ? 1 : -1;
  int err = dx + dy;
  while (x != x1 || y != y1)
  {
    const int e2 = 2 * err;
    if (e2 >= dy)
    {
      err += dy;
      x += sx;
    }
    if (e2 <= dx)
    {
      err += dx;
      y += sy;
    }
    if (x == x1 && y == y1)
    {
      break;
    }
    if (x < 0 || y < 0 || x >= width || y >= height)
    {
      continue;
    }
    int8_t &cell = cells[static_cast<size_t>(y) * width + x];
    if (cell == static_cast<int8_t>(LocalCell::kObstacle))
    {
      return;
    }
    if (cell == static_cast<int8_t>(LocalCell::kUnknown))
    {
      cell = static_cast<int8_t>(LocalCell::kFree);
    }
  }
  if (x1 < 0 || y1 < 0 || x1 >= width || y1 >= height)
  {
    return;
  }
  int8_t &end = cells[static_cast<size_t>(y1) * width + x1];
  if (endpoint_state == static_cast<int8_t>(LocalCell::kObstacle))
  {
    end = endpoint_state;
  }
  else if (end == static_cast<int8_t>(LocalCell::kUnknown))
  {
    end = endpoint_state;
  }
}

} // namespace

float BaseYaw(const Eigen::Matrix3d &world_from_camera)
{
  Eigen::Vector3d forward = world_from_camera.col(2);
  Eigen::Vector2d planar(forward.x(), forward.y());
  if (planar.squaredNorm() < 1e-4)
  {
    // Looking straight down/up: fall back to the camera's right axis.
    forward = world_from_camera.col(0);
    planar = Eigen::Vector2d(forward.x(), forward.y());
  }
  return static_cast<float>(std::atan2(planar.y(), planar.x()));
}

LocalGrid BuildLocalGrid(const DepthFrame &frame, const Rigid &cam_from_world,
                         const DenseConfig &config, double ground_z)
{
  LocalGrid grid;
  const double cell = std::max(0.02, config.occ_cell_size_m);
  const double range = std::max(1.0, config.occ_range_max_m);
  const int n = std::max(1, static_cast<int>(std::ceil(2.0 * range / cell)));
  grid.width = n;
  grid.height = n;
  grid.cell_size = static_cast<float>(cell);
  grid.origin_x = static_cast<float>(-0.5 * n * cell);
  grid.origin_y = static_cast<float>(-0.5 * n * cell);
  grid.cells.assign(static_cast<size_t>(n) * n, static_cast<int8_t>(LocalCell::kUnknown));
  grid.ray_traced = config.occ_ray_tracing;

  if (!frame.resident() || frame.width <= 0 || frame.height <= 0 || frame.fx <= 0.f ||
      frame.fy <= 0.f)
  {
    return grid;
  }

  const Rigid world_from_cam = cam_from_world.inverse();
  const Eigen::Matrix3d R_world_cam = world_from_cam.q.toRotationMatrix();
  const Eigen::Vector3d camera = world_from_cam.t;
  grid.yaw = BaseYaw(R_world_cam);
  const double c = std::cos(grid.yaw);
  const double s = std::sin(grid.yaw);
  // base x = (c,s), base y = (-s,c); this is world->base.
  Eigen::Matrix2d R;
  R << c, s, -s, c;
  const Eigen::Vector2d camera_xy(camera.x(), camera.y());

  std::vector<Endpoint> endpoints;
  endpoints.reserve(static_cast<size_t>(frame.width) * frame.height / 16);
  const int stride = std::max(1, config.occ_pixel_stride);
  const double min_range = std::max(0.0, config.occ_range_min_m);
  const double max_range = range;
  const double min_height = config.occ_min_obstacle_height_m;
  const double max_height = std::max(min_height, config.occ_max_obstacle_height_m);

  for (int v = 0; v < frame.height; v += stride)
  {
    for (int u = 0; u < frame.width; u += stride)
    {
      const size_t pi = static_cast<size_t>(v) * frame.width + u;
      const uint16_t depth_mm = frame.depth_mm[pi];
      if (depth_mm == 0)
      {
        continue;
      }
      const double z = depth_mm * 0.001;
      if (z < min_range || z > max_range)
      {
        continue;
      }
      const Eigen::Vector3d p_cam((u - frame.cx) * z / frame.fx,
                                  (v - frame.cy) * z / frame.fy, z);
      const Eigen::Vector3d p_world = R_world_cam * p_cam + camera;
      const double height = p_world.z() - ground_z;
      LocalCell state;
      if (height < min_height)
      {
        state = LocalCell::kGround;
      }
      else if (height <= max_height)
      {
        state = LocalCell::kObstacle;
      }
      else
      {
        continue;
      }
      const Eigen::Vector2d local = R * (Eigen::Vector2d(p_world.x(), p_world.y()) - camera_xy);
      const int ix = static_cast<int>(std::floor((local.x() - grid.origin_x) / cell));
      const int iy = static_cast<int>(std::floor((local.y() - grid.origin_y) / cell));
      if (ix < 0 || iy < 0 || ix >= n || iy >= n)
      {
        continue;
      }
      endpoints.push_back({ix, iy, static_cast<int8_t>(state)});
    }
  }

  // Obstacles first, so ray tracing cannot paint through them.
  for (const Endpoint &endpoint : endpoints)
  {
    if (endpoint.state == static_cast<int8_t>(LocalCell::kObstacle))
    {
      grid.cells[static_cast<size_t>(endpoint.y) * n + endpoint.x] = endpoint.state;
    }
  }
  const int origin_ix = static_cast<int>(std::floor((0.0 - grid.origin_x) / cell));
  const int origin_iy = static_cast<int>(std::floor((0.0 - grid.origin_y) / cell));
  for (const Endpoint &endpoint : endpoints)
  {
    if (grid.ray_traced)
    {
      RayCast(grid.cells, n, n, origin_ix, origin_iy, endpoint.x, endpoint.y, endpoint.state);
    }
    else
    {
      int8_t &cell_value = grid.cells[static_cast<size_t>(endpoint.y) * n + endpoint.x];
      if (endpoint.state == static_cast<int8_t>(LocalCell::kObstacle))
      {
        cell_value = endpoint.state;
      }
      else if (cell_value == static_cast<int8_t>(LocalCell::kUnknown))
      {
        cell_value = endpoint.state;
      }
    }
  }
  return grid;
}

bool WriteLocalGrid(const std::filesystem::path &path, uint32_t image_id, const LocalGrid &grid)
{
  if (grid.empty())
  {
    return false;
  }
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  if (ec)
  {
    return false;
  }
  const std::filesystem::path tmp = path.string() + ".tmp";
  std::ofstream out(tmp, std::ios::binary);
  if (!out)
  {
    return false;
  }
  out.write(kLocalGridMagic, 4);
  Put(out, kLocalGridVersion);
  Put(out, image_id);
  Put(out, static_cast<uint32_t>(grid.width));
  Put(out, static_cast<uint32_t>(grid.height));
  Put(out, grid.cell_size);
  Put(out, grid.origin_x);
  Put(out, grid.origin_y);
  Put(out, grid.yaw);
  const uint8_t ray = grid.ray_traced ? 1 : 0;
  Put(out, ray);
  out.write(reinterpret_cast<const char *>(grid.cells.data()),
            static_cast<std::streamsize>(grid.cells.size()));
  if (!out)
  {
    return false;
  }
  out.close();
  std::filesystem::rename(tmp, path, ec);
  return !ec;
}

bool MergeLocalGrid(const LocalGrid &source, const Rigid &source_cam_from_world,
                    LocalGrid *target, const Rigid &target_cam_from_world, size_t *outside)
{
  if (target == nullptr || source.empty() || target->empty())
  {
    return false;
  }
  if (std::abs(source.cell_size - target->cell_size) > 1e-4f)
  {
    return false;
  }
  const Rigid source_world = source_cam_from_world.inverse();
  const Rigid target_world = target_cam_from_world.inverse();
  const double source_yaw = BaseYaw(source_world.q.toRotationMatrix());
  const double target_yaw = BaseYaw(target_world.q.toRotationMatrix());
  const double sc = std::cos(source_yaw);
  const double ss = std::sin(source_yaw);
  const double tc = std::cos(target_yaw);
  const double ts = std::sin(target_yaw);
  // world = R_world_base * local + camera_xy; local = R_base_world * (world - camera).
  Eigen::Matrix2d source_to_world;
  source_to_world << sc, -ss, ss, sc;
  Eigen::Matrix2d world_to_target;
  world_to_target << tc, ts, -ts, tc;
  const Eigen::Vector2d source_xy(source_world.t.x(), source_world.t.y());
  const Eigen::Vector2d target_xy(target_world.t.x(), target_world.t.y());
  const double cell = target->cell_size;
  size_t outside_count = 0;

  for (int y = 0; y < source.height; ++y)
  {
    for (int x = 0; x < source.width; ++x)
    {
      const int8_t state = source.cells[static_cast<size_t>(y) * source.width + x];
      if (state == static_cast<int8_t>(LocalCell::kUnknown))
      {
        continue;
      }
      const Eigen::Vector2d source_local(
          source.origin_x + (x + 0.5) * source.cell_size,
          source.origin_y + (y + 0.5) * source.cell_size);
      const Eigen::Vector2d world = source_to_world * source_local + source_xy;
      const Eigen::Vector2d target_local = world_to_target * (world - target_xy);
      const int tx = static_cast<int>(std::floor((target_local.x() - target->origin_x) / cell));
      const int ty = static_cast<int>(std::floor((target_local.y() - target->origin_y) / cell));
      if (tx < 0 || ty < 0 || tx >= target->width || ty >= target->height)
      {
        ++outside_count;
        continue;
      }
      int8_t &target_cell = target->cells[static_cast<size_t>(ty) * target->width + tx];
      if (target_cell == static_cast<int8_t>(LocalCell::kUnknown))
      {
        target_cell = state;
      }
    }
  }
  if (outside != nullptr)
  {
    *outside = outside_count;
  }
  return true;
}

bool ReadLocalGrid(const std::filesystem::path &path, uint32_t *image_id, LocalGrid *grid)
{
  if (image_id == nullptr || grid == nullptr)
  {
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in)
  {
    return false;
  }
  char magic[4];
  if (!in.read(magic, 4) || std::memcmp(magic, kLocalGridMagic, 4) != 0)
  {
    return false;
  }
  uint32_t version = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  uint8_t ray = 0;
  LocalGrid out;
  if (!Get(in, &version) || version != kLocalGridVersion || !Get(in, image_id) ||
      !Get(in, &width) || !Get(in, &height) || !Get(in, &out.cell_size) ||
      !Get(in, &out.origin_x) || !Get(in, &out.origin_y) || !Get(in, &out.yaw) ||
      !Get(in, &ray))
  {
    return false;
  }
  const size_t count = static_cast<size_t>(width) * height;
  if (width == 0 || height == 0 || count > kMaxLocalCells)
  {
    return false;
  }
  out.width = static_cast<int>(width);
  out.height = static_cast<int>(height);
  out.ray_traced = ray != 0;
  out.cells.resize(count);
  if (!in.read(reinterpret_cast<char *>(out.cells.data()), static_cast<std::streamsize>(count)))
  {
    return false;
  }
  *grid = std::move(out);
  return true;
}

} // namespace dense
} // namespace vslam
