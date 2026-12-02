#include "dense_mapper/common/dense_config.h"

#include "utility/config_reader.h"

namespace vslam
{

void DenseConfig::load(ConfigReader &reader)
{
  reader.read("dense_enabled", enabled);
  reader.read("dense_map_type", map_type);
  reader.read("dense_engine_path", engine_path);
  reader.read("dense_rect_width", rect_width);
  reader.read("dense_rect_height", rect_height);
  reader.read("dense_rect_fov_deg", rect_fov_deg);
  reader.read("dense_voxel_m", voxel_m);
  reader.read("dense_truncation_m", truncation_m);
  reader.read("dense_min_range_m", min_range_m);
  reader.read("dense_max_range_m", max_range_m);
  reader.read("dense_min_confidence", min_confidence);
  reader.read("dense_min_visible", min_visible);
  reader.read("dense_weight_reference_range_m", weight_reference_range_m);
  reader.read("dense_saturate_gray", saturate_gray);
  reader.read("dense_integrate_delay_frames", integrate_delay_frames);
  reader.read("dense_pose_track_frames", pose_track_frames);
  reader.read("dense_pose_update_trans_m", pose_update_trans_m);
  reader.read("dense_pose_update_rot_deg", pose_update_rot_deg);
  reader.read("dense_idle_flush_s", idle_flush_s);
  reader.read("dense_carve_free_space", carve_free_space);
  reader.read("dense_carve_weight", carve_weight);
  reader.read("dense_surface_min_weight", surface_min_weight);
  reader.read("dense_edge_ratio", edge_ratio);
  reader.read("dense_replay_max_defer_jobs", replay_max_defer_jobs);
  reader.read("dense_rebuild_redundant_removals", rebuild_redundant_removals);
  reader.read("dense_resident_frames", resident_frames);
  reader.read("dense_publish_period_s", publish_period_s);
  reader.read("dense_submap_max_frames", submap_max_frames);
  reader.read("dense_submap_max_distance_m", submap_max_distance_m);
  reader.read("dense_num_threads", num_threads);
  reader.read("dense_snapshot_period_s", snapshot_period_s);
  reader.read("dense_stats_period_s", stats_period_s);
  reader.read("dense_integrate_pixel_stride", integrate_pixel_stride);
  reader.read("dense_free_empty_blocks", free_empty_blocks);
  reader.read("dense_max_queue_frames", max_queue_frames);
  reader.read("dense_freeze_idle_s", freeze_idle_s);
  reader.read("dense_replay_budget_ms", replay_budget_ms);
  reader.read("dense_replace_sdf_diff", replace_sdf_diff);
  reader.read("dense_replace_min_conf", replace_min_conf);
  reader.read("dense_replace_weight", replace_weight);
}

} // namespace vslam
