#include "dense_mapper/backend/occupancy/occupancy_grid.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <system_error>

namespace vslam
{
namespace dense
{

namespace
{
constexpr int16_t kOccupiedThreshold = 50;
// One miss (-40 with the default 0.40) is enough to call a cell free; a
// stricter -50 would leave once-seen free space unknown in small maps.
constexpr int16_t kFreeThreshold = -30;
constexpr char kGlobalGridMagic[4] = {'O', 'L', 'B', '2'};
constexpr uint32_t kGlobalGridVersion = 2;

template <typename T> void Put(std::ostream &out, const T &value)
{
  out.write(reinterpret_cast<const char *>(&value), sizeof(T));
}

template <typename T> bool Get(std::istream &in, T *value)
{
  return static_cast<bool>(in.read(reinterpret_cast<char *>(value), sizeof(T)));
}
} // namespace

OccupancyGrid::OccupancyGrid(const DenseConfig &config)
    : config_(config),
      hit_weight_(std::max(0.01, config.occ_hit_log_odds) * 100.0),
      miss_weight_(std::max(0.01, config.occ_miss_log_odds) * 100.0),
      min_log_odds_(config.occ_min_log_odds * 100.0),
      max_log_odds_(config.occ_max_log_odds * 100.0)
{
}

void OccupancyGrid::clear()
{
  has_bounds_ = false;
  origin_ix_ = 0;
  origin_iy_ = 0;
  width_ = 0;
  height_ = 0;
  hits_.clear();
  misses_.clear();
}

size_t OccupancyGrid::index(int ix, int iy) const
{
  return static_cast<size_t>(iy - origin_iy_) * width_ + (ix - origin_ix_);
}

void OccupancyGrid::ensureBounds(int min_x, int min_y, int max_x, int max_y)
{
  if (!has_bounds_)
  {
    origin_ix_ = min_x;
    origin_iy_ = min_y;
    width_ = max_x - min_x + 1;
    height_ = max_y - min_y + 1;
    const size_t count = static_cast<size_t>(width_) * height_;
    hits_.assign(count, 0);
    misses_.assign(count, 0);
    has_bounds_ = true;
    return;
  }
  if (min_x >= origin_ix_ && min_y >= origin_iy_ && max_x < origin_ix_ + width_ &&
      max_y < origin_iy_ + height_)
  {
    return;
  }
  // Keep exact content bounds. A margin added at every expansion would leave a
  // large unknown border after a long trajectory.
  const int new_origin_x = std::min(origin_ix_, min_x);
  const int new_origin_y = std::min(origin_iy_, min_y);
  const int new_max_x = std::max(origin_ix_ + width_ - 1, max_x);
  const int new_max_y = std::max(origin_iy_ + height_ - 1, max_y);
  const int new_width = new_max_x - new_origin_x + 1;
  const int new_height = new_max_y - new_origin_y + 1;
  const size_t new_count = static_cast<size_t>(new_width) * new_height;
  std::vector<uint32_t> next_hits(new_count, 0);
  std::vector<uint32_t> next_misses(new_count, 0);
  for (int y = 0; y < height_; ++y)
  {
    const size_t src = static_cast<size_t>(y) * width_;
    const size_t dst = static_cast<size_t>(y + origin_iy_ - new_origin_y) * new_width +
                       (origin_ix_ - new_origin_x);
    std::copy(hits_.begin() + src, hits_.begin() + src + width_, next_hits.begin() + dst);
    std::copy(misses_.begin() + src, misses_.begin() + src + width_, next_misses.begin() + dst);
  }
  hits_.swap(next_hits);
  misses_.swap(next_misses);
  origin_ix_ = new_origin_x;
  origin_iy_ = new_origin_y;
  width_ = new_width;
  height_ = new_height;
}

void OccupancyGrid::add(const LocalGrid &local, const Eigen::Vector2d &camera_xy, float yaw_now)
{
  update(local, camera_xy, yaw_now, true);
}

void OccupancyGrid::remove(const LocalGrid &local, const Eigen::Vector2d &camera_xy, float yaw_now)
{
  update(local, camera_xy, yaw_now, false);
}

void OccupancyGrid::update(const LocalGrid &local, const Eigen::Vector2d &camera_xy,
                           float yaw_now, bool add)
{
  if (local.empty())
  {
    return;
  }
  const double cell_size = std::max(0.02, config_.occ_cell_size_m);
  // LocalGrid coordinates are expressed in the keyframe's gravity-aligned
  // base frame. To put them in the map, rotate by the current absolute base
  // yaw; using only the yaw delta would drop the keyframe's heading.
  const double c = std::cos(yaw_now);
  const double s = std::sin(yaw_now);
  Eigen::Matrix2d R;
  R << c, -s, s, c;

  if (add)
  {
    const double x0 = local.origin_x;
    const double y0 = local.origin_y;
    const double x1 = local.origin_x + local.width * local.cell_size;
    const double y1 = local.origin_y + local.height * local.cell_size;
    const Eigen::Vector2d corners[4] = {
        R * Eigen::Vector2d(x0, y0) + camera_xy, R * Eigen::Vector2d(x1, y0) + camera_xy,
        R * Eigen::Vector2d(x0, y1) + camera_xy, R * Eigen::Vector2d(x1, y1) + camera_xy};
    int min_x = std::numeric_limits<int>::max();
    int min_y = std::numeric_limits<int>::max();
    int max_x = std::numeric_limits<int>::min();
    int max_y = std::numeric_limits<int>::min();
    for (const Eigen::Vector2d &corner : corners)
    {
      const int ix = static_cast<int>(std::floor(corner.x() / cell_size));
      const int iy = static_cast<int>(std::floor(corner.y() / cell_size));
      min_x = std::min(min_x, ix);
      min_y = std::min(min_y, iy);
      max_x = std::max(max_x, ix);
      max_y = std::max(max_y, iy);
    }
    ensureBounds(min_x, min_y, max_x, max_y);
  }
  if (!has_bounds_)
  {
    return;
  }

  const uint32_t kMax = std::numeric_limits<uint32_t>::max();
  for (int y = 0; y < local.height; ++y)
  {
    for (int x = 0; x < local.width; ++x)
    {
      const int8_t state = local.cells[static_cast<size_t>(y) * local.width + x];
      if (state == static_cast<int8_t>(LocalCell::kUnknown))
      {
        continue;
      }
      const Eigen::Vector2d local_point(
          local.origin_x + (x + 0.5) * local.cell_size,
          local.origin_y + (y + 0.5) * local.cell_size);
      const Eigen::Vector2d world = R * local_point + camera_xy;
      const int ix = static_cast<int>(std::floor(world.x() / cell_size));
      const int iy = static_cast<int>(std::floor(world.y() / cell_size));
      if (ix < origin_ix_ || iy < origin_iy_ || ix >= origin_ix_ + width_ ||
          iy >= origin_iy_ + height_)
      {
        continue;
      }
      const size_t i = index(ix, iy);
      if (state == static_cast<int8_t>(LocalCell::kObstacle))
      {
        if (add)
        {
          if (hits_[i] != kMax)
          {
            ++hits_[i];
          }
        }
        else if (hits_[i] > 0)
        {
          --hits_[i];
        }
      }
      else
      {
        if (add)
        {
          if (misses_[i] != kMax)
          {
            ++misses_[i];
          }
        }
        else if (misses_[i] > 0)
        {
          --misses_[i];
        }
      }
    }
  }
}

std::shared_ptr<const DenseOccupancyGrid> OccupancyGrid::snapshot() const
{
  if (!has_bounds_ || width_ <= 0 || height_ <= 0)
  {
    return nullptr;
  }
  auto grid = std::make_shared<DenseOccupancyGrid>();
  grid->frame_id = "global";
  grid->width = width_;
  grid->height = height_;
  grid->resolution = static_cast<float>(std::max(0.02, config_.occ_cell_size_m));
  grid->origin_x = static_cast<float>(origin_ix_ * grid->resolution);
  grid->origin_y = static_cast<float>(origin_iy_ * grid->resolution);
  grid->data.resize(static_cast<size_t>(width_) * height_, -1);
  for (size_t i = 0; i < hits_.size(); ++i)
  {
    if (hits_[i] == 0 && misses_[i] == 0)
    {
      continue;
    }
    double log_odds = static_cast<double>(hits_[i]) * hit_weight_ -
                      static_cast<double>(misses_[i]) * miss_weight_;
    log_odds = std::clamp(log_odds, min_log_odds_, max_log_odds_);
    if (log_odds >= kOccupiedThreshold)
    {
      grid->data[i] = 100;
    }
    else if (log_odds <= kFreeThreshold)
    {
      grid->data[i] = 0;
    }
  }
  grid->revision = ++revision_;
  return grid;
}

bool OccupancyGrid::writeBinary(const std::filesystem::path &path, uint64_t generation) const
{
  if (!has_bounds_ || width_ <= 0 || height_ <= 0)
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
  out.write(kGlobalGridMagic, 4);
  Put(out, kGlobalGridVersion);
  Put(out, generation);
  Put(out, static_cast<float>(std::max(0.02, config_.occ_cell_size_m)));
  Put(out, static_cast<int32_t>(origin_ix_));
  Put(out, static_cast<int32_t>(origin_iy_));
  Put(out, static_cast<uint32_t>(width_));
  Put(out, static_cast<uint32_t>(height_));
  out.write(reinterpret_cast<const char *>(hits_.data()),
            static_cast<std::streamsize>(hits_.size() * sizeof(uint32_t)));
  out.write(reinterpret_cast<const char *>(misses_.data()),
            static_cast<std::streamsize>(misses_.size() * sizeof(uint32_t)));
  if (!out)
  {
    return false;
  }
  out.close();
  std::filesystem::rename(tmp, path, ec);
  return !ec;
}

bool OccupancyGrid::readBinary(const std::filesystem::path &path, uint64_t *generation)
{
  if (generation == nullptr)
  {
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in)
  {
    return false;
  }
  char magic[4];
  if (!in.read(magic, 4) || std::memcmp(magic, kGlobalGridMagic, 4) != 0)
  {
    return false;
  }
  uint32_t version = 0;
  uint64_t gen = 0;
  float cell_size = 0.f;
  int32_t origin_x = 0;
  int32_t origin_y = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  if (!Get(in, &version) || version != kGlobalGridVersion || !Get(in, &gen) ||
      !Get(in, &cell_size) || !Get(in, &origin_x) || !Get(in, &origin_y) ||
      !Get(in, &width) || !Get(in, &height))
  {
    return false;
  }
  const double expected = std::max(0.02, config_.occ_cell_size_m);
  if (std::abs(static_cast<double>(cell_size) - expected) > 1e-4)
  {
    return false;
  }
  const size_t count = static_cast<size_t>(width) * height;
  if (width == 0 || height == 0 || count > 50u * 1000u * 1000u)
  {
    return false;
  }
  std::vector<uint32_t> hits(count);
  std::vector<uint32_t> misses(count);
  if (!in.read(reinterpret_cast<char *>(hits.data()),
               static_cast<std::streamsize>(count * sizeof(uint32_t))) ||
      !in.read(reinterpret_cast<char *>(misses.data()),
               static_cast<std::streamsize>(count * sizeof(uint32_t))))
  {
    return false;
  }
  has_bounds_ = true;
  origin_ix_ = origin_x;
  origin_iy_ = origin_y;
  width_ = static_cast<int>(width);
  height_ = static_cast<int>(height);
  hits_ = std::move(hits);
  misses_ = std::move(misses);
  *generation = gen;
  return true;
}

} // namespace dense
} // namespace vslam
