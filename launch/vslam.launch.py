# ================================================================
# VSLAM 在线运行 launch 文件（ROS2，对应 ROS1 的 vslam.launch）
# 启动: ros2 launch vslam vslam.launch.py
#       ros2 launch vslam vslam.launch.py config:=euroc
#       ros2 launch vslam vslam.launch.py config:=euroc dobag:=true bag:=/path/to/V1_01_easy
# 话题来自 config/<config>/kalibr_*.yaml；ROS1 .bag 需先用 rosbags-convert 转成 rosbag2
# 节点放在 namespace "ov_msckf" 下，因此 OpenVINS 话题为 /ov_msckf/*，与 ROS1 一致
# ================================================================
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    LogInfo,
    OpaqueFunction,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

launch_args = [
    # 日志级别: ALL, DEBUG, INFO, WARNING, ERROR, SILENT
    DeclareLaunchArgument("verbosity", default_value="INFO"),
    # 配置名（config/<config>/estimator_config.yaml，同目录下还有 kalibr_*.yaml 与 vslam.yaml）
    DeclareLaunchArgument("config", default_value="mynteye", description="euroc, mynteye, tum_vi"),
    DeclareLaunchArgument("config_path", default_value="",
                          description="estimator_config.yaml 路径；为空则由 config 推导"),
    DeclareLaunchArgument("namespace", default_value="ov_msckf"),
    # 是否启动 RViz2
    DeclareLaunchArgument("doviz", default_value="true"),
    DeclareLaunchArgument("rviz_config", default_value=""),
    # 是否同时回放 rosbag2
    DeclareLaunchArgument("dobag", default_value="false"),
    DeclareLaunchArgument("bag", default_value=os.path.expanduser("~/datasets/euroc/V1_01_easy")),
    DeclareLaunchArgument("bag_start", default_value="0"),
    DeclareLaunchArgument("bag_rate", default_value="1.0"),
    DeclareLaunchArgument("bag_delay", default_value="1"),
    # SigLIP2 semantic indexer (Python). Needs torch + transformers installed.
    DeclareLaunchArgument("dosemantic", default_value="false"),
    DeclareLaunchArgument("map_root", default_value="/tmp/vslam_map"),
    DeclareLaunchArgument(
        "semantic_model",
        default_value="/home/cyf/vslam_ws/src/vslam/data/models/siglip2-so400m-patch14-384",
    ),
    DeclareLaunchArgument("semantic_topk", default_value="5"),
    DeclareLaunchArgument("semantic_device", default_value="cpu"),
    # SAM3 3D localization: reject masks with confidence below this (0..1).
    DeclareLaunchArgument("semantic_min_score", default_value="0.5"),
    DeclareLaunchArgument("semantic_cloud_topic", default_value="semantic_cloud"),
    # VLM re-rank (passed through to semantic_index_node.py).
    DeclareLaunchArgument("vlm_backend", default_value="qwen",
                          description="qwen | none"),
    DeclareLaunchArgument("vlm_server", default_value="http://10.10.110.150:8001/v1",
                          description="OpenAI-compatible endpoint (Qwen3.5-9B)"),
    DeclareLaunchArgument("vlm_model", default_value="qwen3.5-9b"),
    DeclareLaunchArgument("vlm_think", default_value="on",
                          description="default | on | off"),
    DeclareLaunchArgument("stage1_topk", default_value="12",
                          description="SigLIP over-fetch before VLM re-rank"),
    DeclareLaunchArgument("vlm_workers", default_value="4",
                          description="Parallel VLM requests"),
    DeclareLaunchArgument("vlm_bbox", default_value="on",
                          description="on: pass VLM box to SAM3; off: SAM3 text only"),
]


def launch_setup(context):
    share_dir = get_package_share_directory("vslam")

    config_path = LaunchConfiguration("config_path").perform(context)
    if not config_path:
        config = LaunchConfiguration("config").perform(context)
        config_path = os.path.join(share_dir, "config", config, "estimator_config.yaml")
    if not os.path.isfile(config_path):
        return [LogInfo(msg="ERROR: config file '{}' does not exist - not starting vslam".format(config_path))]

    rviz_config = LaunchConfiguration("rviz_config").perform(context)
    if not rviz_config:
        rviz_config = os.path.join(share_dir, "launch", "display_ros2.rviz")

    # Keyframe 参数请改 config/<config>/vslam.yaml，勿用 ROS param
    vslam_node = Node(
        package="vslam",
        executable="vslam_node",
        name="ov_msckf",
        namespace=LaunchConfiguration("namespace"),
        output="screen",
        parameters=[
            {"verbosity": LaunchConfiguration("verbosity")},
            {"config_path": config_path},
        ],
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        condition=IfCondition(LaunchConfiguration("doviz")),
        output="log",
        arguments=["-d", rviz_config, "--ros-args", "--log-level", "warn"],
    )

    bag_play = ExecuteProcess(
        condition=IfCondition(LaunchConfiguration("dobag")),
        cmd=[
            "ros2", "bag", "play", LaunchConfiguration("bag"),
            "--rate", LaunchConfiguration("bag_rate"),
            "--start-offset", LaunchConfiguration("bag_start"),
            "--delay", LaunchConfiguration("bag_delay"),
        ],
        output="screen",
    )

    # CPU by default: share the laptop GPU with VSLAM (SIFT/MixVPR/S2M2) without
    # stalling SigLIP2 inference. Override with semantic_device:=cuda if desired.
    semantic_node = Node(
        package="vslam",
        executable="semantic_index_node.py",
        name="semantic_index",
        condition=IfCondition(LaunchConfiguration("dosemantic")),
        output="screen",
        emulate_tty=True,
        arguments=[
            "--map-root", LaunchConfiguration("map_root"),
            "--model", LaunchConfiguration("semantic_model"),
            "--topk", LaunchConfiguration("semantic_topk"),
            "--device", LaunchConfiguration("semantic_device"),
            "--min-sam3-score", LaunchConfiguration("semantic_min_score"),
            "--cloud-topic", LaunchConfiguration("semantic_cloud_topic"),
            "--vlm-backend", LaunchConfiguration("vlm_backend"),
            "--vlm-server", LaunchConfiguration("vlm_server"),
            "--vlm-model", LaunchConfiguration("vlm_model"),
            "--vlm-think", LaunchConfiguration("vlm_think"),
            "--stage1-topk", LaunchConfiguration("stage1_topk"),
            "--vlm-workers", LaunchConfiguration("vlm_workers"),
            "--vlm-bbox", LaunchConfiguration("vlm_bbox"),
        ],
    )

    return [vslam_node, rviz_node, bag_play, semantic_node]


def generate_launch_description():
    ld = LaunchDescription(launch_args)
    # 后台 OpenMP 并行区结束后不要自旋等待, 避免 dense/Ceres 偷走 VIO 的 CPU。
    # 必须在节点进程启动前设置, libgomp 只在初始化时读取。
    ld.add_action(SetEnvironmentVariable("OMP_WAIT_POLICY", "PASSIVE"))
    ld.add_action(SetEnvironmentVariable("GOMP_SPINCOUNT", "0"))
    ld.add_action(SetEnvironmentVariable("OMP_NUM_THREADS", "2"))
    ld.add_action(SetEnvironmentVariable("OMP_PROC_BIND", "false"))
    ld.add_action(OpaqueFunction(function=launch_setup))
    return ld
