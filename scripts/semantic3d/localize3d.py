"""Stage-2 localization: text query + retrieved keyframe -> 3D point cloud.

Combines my semantic retrieval hit (image_id), SAM3 text-prompted segmentation
on the RGB keyframe, my verified point-cloud transformation, and multi-view
fusion. We use IR-left depth as the RGB camera's depth and do NOT apply any
RGB<->IR transform. Pose comes from the DFR2 (rectified-left-IR cam_from_world,
kept current by the dense mapper).

Per frame:
  RGB image -> SAM3(query) -> best_mask (RGB res)
    -> scale_mask_to_depth -> IR res
    -> DFR2 -> project_mask_to_3d_cloud -> world (N,3)
Skipped (no 3D) when: no RGB image, no SAM3 mask, or no DFR2 depth frame.

Multi-view (localize3d_multi): run per top-K retrieved frame, concatenate,
voxel-downsample, centroid + bbox.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

try:
    from .depth_reader import load_depth_frame
    from .projection import project_depth_frame, scale_mask_to_depth, voxel_downsample
except ImportError:
    from depth_reader import load_depth_frame  # type: ignore
    from projection import project_depth_frame, scale_mask_to_depth, voxel_downsample  # type: ignore


def _load_rgb(rgb_path: Path) -> Optional[np.ndarray]:
    from PIL import Image

    if not rgb_path.is_file():
        return None
    return np.array(Image.open(rgb_path).convert("RGB"))


def localize3d(
    query: str,
    image_id: int,
    map_dir,
    sam3,
    rgb_path=None,
    retrieval_score: float = 0.0,
    depth_range: tuple = (0.1, 20.0),
    min_conf: float = 0.0,
    min_sam3_score: float = 0.5,
    max_points: Optional[int] = None,
    cache_key: Optional[tuple] = None,
    bbox: Optional[list] = None,
) -> dict:
    """One retrieved keyframe -> world-frame 3D point cloud for `query`."""
    map_dir = Path(map_dir)
    frame_id = int(image_id)

    if rgb_path is None:
        rgb_path = map_dir / "images" / "left_rgb" / f"{frame_id:06d}_0000000000.png"
    rgb_path = Path(rgb_path)

    out = {
        "query": query, "frame_id": frame_id, "retrieval_score": float(retrieval_score),
        "sam3_score": 0.0, "detected": False, "point_cloud": None, "centroid": None,
        "has_rgb": False, "has_depth": False, "mask_px": 0,
        "seg_mode": "none", "box_overlap": 0.0, "mask_box_iou": 0.0,
        "verify_ok": False, "mask_image_ratio": 0.0, "mask_box_ratio": 0.0,
    }

    # Find RGB if the exact name wasn't given (state.db uses <id:06d>_<ts>.png).
    if not rgb_path.is_file():
        rgb_dir = map_dir / "images" / "left_rgb"
        cands = sorted(rgb_dir.glob(f"{frame_id:06d}_*.png"))
        if cands:
            rgb_path = cands[0]
    rgb = _load_rgb(rgb_path)
    if rgb is None:
        return out
    out["has_rgb"] = True
    out["rgb_path"] = str(rgb_path)

    # SAM3 text-prompted segmentation on RGB.
    seg = sam3.segment(rgb, query, box=bbox, cache_key=cache_key or (query, frame_id))
    mask_rgb = seg["best_mask"]
    out["sam3_score"] = float(seg["best_score"])
    out["mask_px"] = 0 if mask_rgb is None else int(mask_rgb.sum())
    out["mask"] = mask_rgb
    out["seg_mode"] = seg.get("mode", "text")
    out["box_overlap"] = float(seg.get("box_overlap", 0.0))
    out["mask_box_iou"] = float(seg.get("mask_box_iou", 0.0))
    verify = seg.get("verify") or {}
    out["verify_ok"] = bool(verify.get("ok", False))
    out["mask_image_ratio"] = float(verify.get("mask_image_ratio", 0.0))
    out["mask_box_ratio"] = float(verify.get("mask_box_ratio", 0.0))
    if mask_rgb is None or out["sam3_score"] < min_sam3_score:
        # No mask, or too low confidence -> reject (avoid projecting background).
        return out
    out["detected"] = True

    # Point cloud transformation (IR depth as RGB depth; no RGB<->IR transform).
    frame = load_depth_frame(map_dir, frame_id, pixels=True)
    if frame is None:
        out["detected"] = True  # object seen, but no dense depth frame
        out["has_depth"] = False
        return out
    out["has_depth"] = True
    mask_ir = scale_mask_to_depth(mask_rgb, (frame.height, frame.width))
    cloud = project_depth_frame(
        frame, mask=mask_ir, depth_range=depth_range, min_conf=min_conf, max_points=max_points,
    )
    out["point_cloud"] = cloud
    if cloud is not None and len(cloud) > 0:
        out["centroid"] = cloud.mean(axis=0)
    return out


def _voxel_keys(cloud: np.ndarray, voxel: float = 0.05) -> set:
    keys = np.unique(np.floor(np.asarray(cloud) / voxel).astype(np.int64), axis=0)
    return {tuple(int(v) for v in row) for row in keys}


def _clouds_overlap(a: set, b: set) -> bool:
    """True when the clouds touch, allowing a one-voxel gap (~5 cm)."""
    if not a or not b:
        return False
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    for x, y, z in small:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if (x + dx, y + dy, z + dz) in large:
                        return True
    return False


def _select_consistent_clouds(per_frame: list) -> tuple:
    """Fuse only clouds that land on the same object.

    Two keyframes that segment different things produce two separated blobs.
    Group clouds that overlap in the map, then keep the group with the
    highest total SAM3 score. A single frame is kept as-is.
    """
    indexed = []
    for i, frame in enumerate(per_frame):
        cloud = frame.get("point_cloud")
        if cloud is None or len(cloud) == 0:
            frame["fused"] = False
            continue
        indexed.append(i)
        frame["fused"] = False
    if not indexed:
        return None, [], []

    keys = [_voxel_keys(per_frame[i]["point_cloud"]) for i in indexed]
    parent = list(range(len(indexed)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(indexed)):
        for j in range(i + 1, len(indexed)):
            if _clouds_overlap(keys[i], keys[j]):
                parent[find(i)] = find(j)

    groups = {}
    for i in range(len(indexed)):
        groups.setdefault(find(i), []).append(i)
    best = max(
        groups.values(),
        key=lambda group: (
            sum(float(per_frame[indexed[i]].get("sam3_score") or 0.0) for i in group),
            sum(len(per_frame[indexed[i]]["point_cloud"]) for i in group),
        ),
    )
    kept_idx = [indexed[i] for i in best]
    dropped_idx = [indexed[i] for i in range(len(indexed)) if i not in best]
    for i in kept_idx:
        per_frame[i]["fused"] = True
    cloud = np.vstack([per_frame[i]["point_cloud"] for i in kept_idx])
    kept_ids = [int(per_frame[i]["frame_id"]) for i in kept_idx]
    dropped_ids = [int(per_frame[i]["frame_id"]) for i in dropped_idx]
    return cloud, kept_ids, dropped_ids


def localize3d_multi(
    query: str,
    image_ids,
    map_dir,
    sam3,
    retrieval_scores=None,
    top_k: Optional[int] = None,
    rgb_names: Optional[dict] = None,
    voxel: float = 0.0,
    depth_range: tuple = (0.1, 20.0),
    min_conf: float = 0.0,
    bboxes: Optional[dict] = None,
    **kw,
) -> dict:
    """Top-K retrieved keyframes -> fused world-frame 3D point cloud."""
    ids = list(image_ids)
    if top_k is not None:
        ids = ids[:top_k]
    retrieval_scores = retrieval_scores or {}

    map_dir = Path(map_dir)

    per_frame = []
    clouds = []
    for iid in ids:
        rgb_path = None
        if rgb_names is not None and iid in rgb_names:
            rgb_path = map_dir / "images" / rgb_names[iid]
        res = localize3d(
            query, int(iid), map_dir, sam3, rgb_path=rgb_path,
            retrieval_score=retrieval_scores.get(int(iid), 0.0),
            depth_range=depth_range, min_conf=min_conf,
            bbox=(bboxes or {}).get(int(iid)),
            **kw,
        )
        per_frame.append(res)

    cloud, kept_ids, dropped_ids = _select_consistent_clouds(per_frame)
    if cloud is not None and voxel > 0:
        cloud = voxel_downsample(cloud, voxel)

    return {
        "query": query,
        "point_cloud": cloud,
        "centroid": (cloud.mean(axis=0) if cloud is not None and len(cloud) else None),
        "bbox": (
            {"min": cloud.min(axis=0).tolist(), "max": cloud.max(axis=0).tolist()}
            if cloud is not None and len(cloud) else None
        ),
        "num_points": int(len(cloud)) if cloud is not None else 0,
        "num_frames": len(kept_ids),
        "kept_frame_ids": kept_ids,
        "dropped_frame_ids": dropped_ids,
        "per_frame": per_frame,
    }
