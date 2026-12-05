/*
 * @Description: MapManager — create Map session, ingest keyframes, save images.
 * @Author: che yifan
 * @Date: 2026-08-16
 */
#ifndef VSLAM_MAP_MANAGER_MAP_MANAGER_H
#define VSLAM_MAP_MANAGER_MAP_MANAGER_H

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <functional>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "dense_mapper/dense_mapper.h"
#include "keyframe_select/keyframe.h"
#include "keyframe_select/keyframe_queue.h"
#include "map_manager/map.h"
#include "map_manager/map_store.h"
#include "semantic_index/semantic_event_writer.h"
#include "visualization/map_viz_types.h"

namespace colmap
{
  class OnlineIncrementalMapper;
}

namespace vslam
{

  class ImageWriter;

  struct SiftExtractConfig
  {
    bool use_gpu = false;
    std::string gpu_index = "-1";
    int max_num_features = 8192;
    int first_octave = -1;
    int num_octaves = 4;
    int octave_resolution = 3;
    double peak_threshold = 0.02 / 3.0;
    double edge_threshold = 10.0;
    bool estimate_affine_shape = false;
    int max_num_orientations = 2;
    bool upright = false;
    int max_image_size = -1;

    /// Reads this struct's keys from vslam.yaml.
    void load(ConfigReader &reader);
  };

  struct MatchConfig
  {
    bool use_gpu = false;
    std::string gpu_index = "-1";
    int overlap = 10;
    double spatial_max_distance = 10.0;
    double spatial_max_angle_deg = 60.0;
    int spatial_max_num_images = 10;
    int num_threads = -1;
    int max_num_matches = 2048;
    double max_ratio = 0.8;
    double max_distance = 0.7;
    bool cross_check = true;
    bool cpu_brute_force_matcher = false;
    int min_num_inliers = 15;
    double max_error = 4.0;
    bool e_only = true;
    bool detect_watermark = false;
    bool use_degensac = false;
    int ransac_min_num_trials = 30;
    int ransac_max_num_trials = 500;
    double ransac_confidence = 0.99;

    /// Reads this struct's keys from vslam.yaml.
    void load(ConfigReader &reader);
  };

  struct MapperConfig
  {
    int min_num_inliers = 15;
    int init_min_points = 50;
    double init_min_tri_angle_deg = 5.0;
    double init_min_baseline_m = 0.3;
    int abs_pose_min_num_inliers = 50;
    double abs_pose_max_error = 1.0;
    double abs_pose_min_inlier_ratio = 0.25;
    int ba_local_num_images = 0;
    int ba_min_covisibility_points = 15;
    double filter_max_reproj_error = 1.0;
    double filter_min_tri_angle = 1.5;
    double filter_two_view_min_tri_angle = 8.0;
    int tri_max_transitivity = 1;
    double tri_create_max_angle_error = 2.0;
    double tri_continue_max_angle_error = 2.0;
    double tri_merge_max_reproj_error = 4.0;
    double tri_complete_max_reproj_error = 4.0;
    int tri_complete_max_transitivity = 5;
    double tri_min_angle = 1.5;
    bool tri_ignore_two_view_tracks = false;
    int local_map_num_images = 15;
    double local_map_search_radius_px = 15.0;
    double local_map_refine_radius_px = 4.0;
    double local_map_max_desc_distance = 0.7;
    double local_map_max_ratio = 0.9;
    double scale_check_max_ratio = 0.0;
    int local_map_spatial_num_images = 0;
    double local_map_spatial_max_distance_m = 2.0;
    double local_map_spatial_max_angle_deg = 45.0;
    double ba_vio_prior_rot_sigma_deg = 1.0;
    double ba_vio_prior_trans_sigma_m = 0.02;
    double ba_vio_prior_trans_sigma_ratio = 0.03;
    int ba_vio_prior_max_gap = 5;
    double ba_vio_gravity_sigma_deg = 0.3;
    int ba_fixed_min_points = 0;
    int ba_loop_max_num_iterations = 50;
    /// Ceres threads for local / loop BA. <=0 uses all cores (hurts VIO).
    int ba_num_threads = 2;
    double ba_loop_pose_prior_rot_sigma_deg = 2.0;
    double ba_loop_pose_prior_trans_sigma_m = 0.05;
    int ba_loop_min_point_track_length = 3;
    double ba_loop_min_point_tri_angle_deg = 2.0;
    int ba_min_window_images = 4;
    int ba_temporal_window_images = 5;
    int sparse_write_every_n = 10;
    /// Maximum number of pre-initialization keyframes kept on disk waiting for
    /// the first successful registration. Excess candidates are rolled back.
    int pending_max_frames = 5;
    bool capacity_enabled = false;
    double capacity_voxel_m = 1.0;
    double capacity_view_angle_deg = 25.0;
    int capacity_max_per_cell = 1;
    /// Delete culled / dropped keyframes from database.db and images/ on exit.
    bool compact_database_on_exit = false;

    /// Reads this struct's keys from vslam.yaml.
    void load(ConfigReader &reader);
  };

  struct LoopCloserConfig
  {
    bool enabled = true;
    std::string mixvpr_engine_path;
    bool mixvpr_use_gpu = true;
    std::string mixvpr_gpu_index = "-1";
    int cooldown_num_images = 10;
    int min_frame_gap = 20;
    double max_distance = 10.0;
    double max_view_angle_deg = 60.0;
    double min_mixvpr_score = 0.4;
    int topk = 5;
    int min_covisibility_points = 15;
    int min_candidate_points = 0;
    int min_num_matches = 20;
    int min_num_verified_matches = 40;
    int min_num_3d_correspondences = 20;
    int min_num_3d_inliers = 20;
    bool correct_local = true;
    int max_correct_connected = 20;
    double pnp_max_error = 3.0;
    double guided_radius_px = 7.5;
    double scale_check_max_ratio = 0.0;
    bool island_2d3d = true;
    double island_epipolar_px = 4.0;
    double max_rot_vs_essential_deg = 3.0;
    double max_correction_m = 3.0;
    double max_correction_deg = 20.0;
    int pose_graph_min_covis = 50;
    int pose_graph_covis_max_per_node = 4;
    bool pose_graph_4dof = true;
    bool pose_graph_vio_odometry = false;
    double pose_graph_odom_rot_sigma_deg = 1.0;
    double pose_graph_odom_trans_sigma_m = 0.02;
    double pose_graph_odom_trans_sigma_ratio = 0.03;
    double pose_graph_loop_min_rot_sigma_deg = 0.2;
    double pose_graph_loop_min_trans_sigma_m = 0.02;
    /// Ceres threads for the pose-graph solve. <=0 uses all cores.
    int pose_graph_num_threads = 2;
    bool rover_enabled = true;
    double rover_min_threshold_m = 0.5;
    double rover_threshold_ratio = 0.01;
    double fuse_radius_px = 6.0;
    double fuse_max_point_distance = 0.2;

    // Relocalization on a resumed map.
    int reloc_topk = 5;
    double reloc_min_mixvpr_score = 0.5;
    int reloc_min_num_matches = 30;
    int reloc_min_num_3d_correspondences = 40;
    int reloc_min_inliers = 80;
    double reloc_max_rot_vs_essential_deg = 3.0;

    /// Reads this struct's keys from vslam.yaml.
    void load(ConfigReader &reader);
  };

  struct MapManagerConfig
  {
    MapConfig map;
    std::vector<CameraParams> cameras;
    SiftExtractConfig sift;
    MatchConfig match;
    MapperConfig mapper;
    LoopCloserConfig loop;
    DenseConfig dense;
    SemanticConfig semantic;

    /// Reads every sub-config from vslam.yaml; cameras come from the estimator config.
    void load(ConfigReader &reader);
  };

  /**
   * @brief Owns a Map session and consumes KeyframeQueue.
   *
   * Map owns directories + COLMAP database.
   * MapManager registers the image (WriteImage), hands the pixels straight to
   * OnlineIncrementalMapper::Process and writes the image files on a
   * background thread (ImageWriter).
   */
  class MapManager
  {
  public:
    explicit MapManager(const MapManagerConfig &config);
    ~MapManager();

    MapManager(const MapManager &) = delete;
    MapManager &operator=(const MapManager &) = delete;

    /// Create Map and initialize directories + database.
    bool createMap();

    /// Register the keyframe in database.db, Process() it from memory and queue
    /// the left (and right) image for writing to disk.
    bool addKeyframe(const Keyframe &keyframe);

    void startKeyframeConsumer(const std::shared_ptr<KeyframeQueue> &keyframe_queue);
    void stopKeyframeConsumer();

    std::shared_ptr<Map> getMap() const;
    const MapManagerConfig &getConfig() const;
    std::size_t frameCount() const;
    /// Installs the visualization sink and immediately publishes the map that is
    /// currently loaded, so a resumed session shows the existing keyframes and
    /// points in RViz before the first keyframe of this session is processed.
    void setVisualizationCallback(
        std::function<void(const MapVisualizationSnapshot &)> callback);
    /// Surface cloud of the TSDF. May be invoked from the dense thread.
    void setDenseCloudCallback(DenseMapper::CloudCallback callback);

    /// Publish the current reconstruction (restored map + every processed
    /// keyframe) to the visualization callback. No-op when no callback is set,
    /// the map is still empty, or nothing changed since the last call and the
    /// periodic refresh is not due yet. Meant to be driven by a timer on the
    /// visualization thread; the keyframe consumer never publishes.
    void publishVisualization();

  private:
    void keyframeConsumerLoop();
    /// Next free COLMAP image_id (= max existing id + 1, or 1 if empty).
    uint32_t nextImageIdFromDatabase(const Map &map) const;
    /// Open DB (path lock) → WriteImage(use_image_id) → Close.
    /// Returns COLMAP image_id, or 0 on failure.
    uint32_t writeKeyframeImage(const Map &map,
                                const Keyframe &keyframe,
                                const std::string &relative_name,
                                uint32_t image_id) const;
    /// Delete the COLMAP image row + features and the state ledger entry.
    void discardKeyframe(uint32_t image_id);
    /// Remove left/right/RGB image files for a committed keyframe (idempotent).
    void deleteImageFiles(const std::string &file_name);
    /// Enqueue the keyframe images and flip its ledger state to committed.
    void commitKeyframe(uint32_t image_id, const std::string &file_name,
                        const Keyframe &keyframe);
    /// Reconcile the state ledger against DB/sparse on startup.
    void recoverState();
    /// Delete every non-committed keyframe (pending/culled) from DB and disk.
    void gcUncommitted();

    /// Candidate keyframe held in memory while the mapper waits for the first
    /// successful initialization (no pose yet, so its images are not written).
    struct PendingFrame
    {
      uint32_t image_id = 0;
      std::string file_name;
      Keyframe kf;
    };

    MapManagerConfig config_;
    std::shared_ptr<Map> map_;
    std::unique_ptr<colmap::OnlineIncrementalMapper> incremental_mapper_;
    /// Next COLMAP image_id to assign (also used as the on-disk name prefix).
    std::size_t frame_count_ = 1;

    std::shared_ptr<KeyframeQueue> keyframe_queue_;
    std::atomic<bool> stop_consumer_{false};
    std::thread consumer_thread_;
    mutable std::mutex mutex_;
    /// Guards the mapper/reconstruction: Process() runs on the consumer thread
    /// while publishVisualization() can be triggered from the ROS thread.
    std::mutex mapper_mutex_;
    /// Last image handed to the mapper, used as the "current" keyframe marker.
    /// Only touched while holding mapper_mutex_.
    uint32_t last_processed_image_id_ = 0;
    /// Set after every Process(); only touched while holding mapper_mutex_.
    bool viz_dirty_ = true;
    /// Serializes publishVisualization() callers and guards last_viz_publish_.
    std::mutex viz_publish_mutex_;
    std::chrono::steady_clock::time_point last_viz_publish_{};
    std::function<void(const MapVisualizationSnapshot &)> visualization_callback_;
    std::unique_ptr<DenseMapper> dense_mapper_;
    DenseMapper::CloudCallback dense_cloud_callback_;
    /// Nothing reads the files back during the session; they are for resume
    /// and offline use.
    std::unique_ptr<ImageWriter> image_writer_;
    /// Keyframe lifecycle ledger (<map>/state/state.db).
    std::unique_ptr<MapStore> store_;
    /// Pre-initialization candidates awaiting their first pose.
    std::deque<PendingFrame> pending_frames_;
  };

} // namespace vslam

#endif // VSLAM_MAP_MANAGER_MAP_MANAGER_H
