"""SAM3 (Segment Anything Model 3) text-prompted segmentation wrapper.

Aligns with memory-over-maps' sam3_segmenter.py. SAM3 requires CUDA.

Install (one of):
  pip install sam3                                  # PyPI 0.1.4+
  git clone https://github.com/facebookresearch/sam3 && pip install -e sam3   # MoM's path
Model weights: build_sam3_image_model(load_from_HF=True) downloads once.

Returns {'best_mask': (H,W) bool | None, 'best_score': float, 'mode': str}.

The VLM bbox is only a coarse prior: a text-only mask is accepted when it
passes a center/intersection/area check against the box; otherwise SAM3 runs
text-only on a crop expanded by one full box size and the result is pasted back.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import torch
    from PIL import Image
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    Image = None  # type: ignore

logger = logging.getLogger(__name__)

_EMPTY_RESULT = {"best_mask": None, "best_score": 0.0}


def default_sam3_dirs():
    """Candidate local weight dirs (robust for both source and install layouts)."""
    try:
        from model_paths import candidate_dirs

        return candidate_dirs()
    except Exception:  # noqa: BLE001
        root = Path(__file__).resolve().parents[1]  # .../vslam
        return [
            root / "data" / "models" / "sam3",
            root / "data" / "model" / "sam3",
            root / "data" / "models",
            root / "data" / "model",
        ]


def find_local_sam3_weights() -> Optional[str]:
    """Return a local sam3.pt if downloaded under any data/models dir."""
    try:
        from model_paths import find_sam3_weights

        found = find_sam3_weights()
        if found is not None:
            return found
    except Exception:  # noqa: BLE001
        pass
    for d in default_sam3_dirs():
        for cand in (d / "sam3.pt", d / "sam3" / "sam3.pt", d / "sam3.pt"):
            if cand.is_file():
                return str(cand)
    return None


def find_local_bpe() -> Optional[str]:
    try:
        from model_paths import find_sam3_bpe

        found = find_sam3_bpe()
        if found is not None:
            return found
    except Exception:  # noqa: BLE001
        pass
    for d in default_sam3_dirs():
        for cand in (d / "bpe_simple_vocab_16e6.txt.gz", d / "sam3" / "bpe_simple_vocab_16e6.txt.gz"):
            if cand.is_file():
                return str(cand)
    return None



# ── bbox helpers (box is normalized xyxy: [x1,y1,x2,y2] in 0..1) ──────────

def _norm_xyxy(box) -> Optional[list]:
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except Exception:  # noqa: BLE001
        return None
    x1, x2 = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
    y1, y2 = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
    if x2 - x1 < 1e-3 or y2 - y1 < 1e-3:
        return None
    return [x1, y1, x2, y2]


def _box_px(box, width: int, height: int) -> tuple:
    x1, y1, x2, y2 = box
    return (int(round(x1 * width)), int(round(y1 * height)),
            int(round(x2 * width)), int(round(y2 * height)))


def _box_mask(shape: tuple, box) -> "np.ndarray":
    h, w = shape
    m = np.zeros((h, w), dtype=bool)
    x1, y1, x2, y2 = _box_px(box, w, h)
    m[max(0, y1):max(0, min(h, y2)), max(0, x1):max(0, min(w, x2))] = True
    return m


def _mask_in_box(mask: "np.ndarray", box_m: "np.ndarray") -> float:
    """Fraction of the mask that falls inside the box (0..1)."""
    if mask is None or not mask.any():
        return 0.0
    return float((mask & box_m).sum()) / float(mask.sum())


def _iou_xyxy(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return float(inter / ua) if ua > 1e-9 else 0.0


def _mask_bbox_norm(mask, shape) -> Optional[list]:
    h, w = shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h]


def _expand_box(box, margin: float) -> list:
    """Expand a normalized xyxy box by `margin` of its own width/height per side."""
    x1, y1, x2, y2 = box
    bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
    return [max(0.0, x1 - bw * margin), max(0.0, y1 - bh * margin),
            min(1.0, x2 + bw * margin), min(1.0, y2 + bh * margin)]


def _box_area_px(box, shape) -> float:
    h, w = shape
    return max(1.0, (box[2] - box[0]) * w * (box[3] - box[1]) * h)


def _point_in_mask(mask, point, shape) -> bool:
    h, w = shape
    x = min(w - 1, max(0, int(round(point[0] * (w - 1)))))
    y = min(h - 1, max(0, int(round(point[1] * (h - 1)))))
    return bool(mask[y, x])


def _mask_matches_box(mask, box, shape, margin: float) -> dict:
    """Check whether a text-prompted mask corresponds to the VLM box.

    The box is a coarse prior, so it is expanded by `margin` first. A mask
    passes when its center is in the expanded box (or the box center is in the
    mask), when it intersects the expanded box at all, and when its area is
    plausible both relative to the image and to the box.
    """
    out = {
        "ok": False, "center_in_box": False, "box_center_in_mask": False,
        "intersect": False, "area_ok": False, "mask_image_ratio": 0.0,
        "mask_box_ratio": 0.0, "box_overlap": 0.0,
    }
    if mask is None or not mask.any():
        return out
    h, w = shape
    expanded = _expand_box(box, margin)
    box_m = _box_mask(shape, expanded)
    mask_bbox = _mask_bbox_norm(mask, shape)
    if mask_bbox is None:
        return out

    mask_center = ((mask_bbox[0] + mask_bbox[2]) * 0.5,
                   (mask_bbox[1] + mask_bbox[3]) * 0.5)
    box_center = ((expanded[0] + expanded[2]) * 0.5,
                  (expanded[1] + expanded[3]) * 0.5)
    center_in_box = (expanded[0] <= mask_center[0] <= expanded[2]
                     and expanded[1] <= mask_center[1] <= expanded[3])
    box_center_in_mask = _point_in_mask(mask, box_center, shape)
    intersect = bool((mask & box_m).any())

    mask_px = int(mask.sum())
    image_ratio = mask_px / float(h * w)
    box_ratio = mask_px / _box_area_px(expanded, shape)
    area_ok = (SAM3Segmenter.MIN_MASK_IMAGE_RATIO <= image_ratio <= SAM3Segmenter.MAX_MASK_IMAGE_RATIO
               and SAM3Segmenter.MIN_MASK_BOX_RATIO <= box_ratio <= SAM3Segmenter.MAX_MASK_BOX_RATIO)
    out.update({
        "ok": bool((center_in_box or box_center_in_mask) and intersect and area_ok),
        "center_in_box": bool(center_in_box),
        "box_center_in_mask": bool(box_center_in_mask),
        "intersect": intersect,
        "area_ok": bool(area_ok),
        "mask_image_ratio": float(image_ratio),
        "mask_box_ratio": float(box_ratio),
        "box_overlap": _mask_in_box(mask, box_m),
    })
    return out


def _crop_around(image, box, margin: float = 0.10):
    """Crop `image` at `box` (normalized xyxy) expanded by `margin`, return (crop, offset_xy)."""
    w, h = image.size
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0.0, x1 - bw * margin); x2 = min(1.0, x2 + bw * margin)
    y1 = max(0.0, y1 - bh * margin); y2 = min(1.0, y2 + bh * margin)
    px = _box_px([x1, y1, x2, y2], w, h)
    crop = image.crop(px)
    return crop, (px[0], px[1])


def _paste_mask(mask_crop, shape, offset) -> "np.ndarray":
    h, w = shape
    out = np.zeros((h, w), dtype=bool)
    ox, oy = offset
    ch, cw = mask_crop.shape[:2]
    x2 = min(w, ox + cw); y2 = min(h, oy + ch)
    if x2 <= ox or y2 <= oy:
        return out
    out[oy:y2, ox:x2] = mask_crop[:y2 - oy, :x2 - ox]
    return out


def _extract_best(mask_data, score_data) -> dict:
    """Pick the highest-scoring mask from raw mask/score arrays (robust to shapes)."""
    if mask_data is None or len(mask_data) == 0:
        return dict(_EMPTY_RESULT)

    if torch is not None and isinstance(mask_data, torch.Tensor):
        mask_data = (mask_data.float() if mask_data.dtype == torch.bfloat16 else mask_data).cpu().numpy()

    if score_data is not None:
        if hasattr(score_data, "cpu"):
            score_data = (score_data.float() if getattr(score_data, "dtype", None) == torch.bfloat16 else score_data).cpu().numpy()
        if isinstance(score_data, np.ndarray):
            scores = score_data.reshape(-1).astype(float) if score_data.size else np.array([0.0])
        else:
            scores = np.array([float(s) for s in score_data]) if len(score_data) else np.array([0.0])
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
    else:
        best_idx = 0
        best_score = 1.0

    if isinstance(mask_data, np.ndarray):
        if mask_data.ndim == 4:
            best_mask = mask_data[best_idx, 0].astype(bool)
        elif mask_data.ndim == 3:
            best_mask = mask_data[best_idx].astype(bool)
        elif mask_data.ndim == 2:
            best_mask = mask_data.astype(bool)
        else:
            return dict(_EMPTY_RESULT)
    else:
        m = mask_data[best_idx]
        if hasattr(m, "cpu"):
            m = m.cpu().numpy()
        if m.ndim == 3:
            m = m.squeeze(0)
        best_mask = m.astype(bool)

    return {"best_mask": best_mask, "best_score": best_score}


class SAM3Segmenter:
    """Text-prompted segmentation using SAM3."""

    def __init__(
        self,
        device: str = "cuda",
        confidence_threshold: float = 0.0,
        batch_size: int = 2,
        checkpoint_path: Optional[str] = None,
        load_from_HF: bool = True,
        bpe_path: Optional[str] = None,
        enable_segmentation: bool = True,
    ):
        if torch is None:
            raise ImportError("PyTorch is required for SAM3.")
        try:
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model
        except ImportError as e:
            raise ImportError(
                "SAM3 not installed. Run `pip install sam3` or "
                "`git clone https://github.com/facebookresearch/sam3 && pip install -e sam3`."
            ) from e

        if not device.startswith("cuda"):
            logger.warning("SAM3 upstream only supports CUDA; requested device=%s", device)
        if not torch.cuda.is_available():
            raise RuntimeError("SAM3 requires a CUDA GPU, but torch.cuda.is_available() is False.")

        self.device = device
        self.confidence_threshold = confidence_threshold
        self.batch_size = batch_size

        # Auto-use weights under <vslam>/data/models/sam3/sam3.pt if present,
        # so no explicit path is needed after the manual download.
        if checkpoint_path is None:
            checkpoint_path = find_local_sam3_weights()
        if bpe_path is None:
            bpe_path = find_local_bpe()

        model_kwargs = dict(device=device, load_from_HF=load_from_HF, enable_segmentation=enable_segmentation)
        if checkpoint_path is not None:
            # Local checkpoint -> skip download_ckpt_from_hf() (offline; HF repo facebook/sam3 is gated).
            model_kwargs["checkpoint_path"] = checkpoint_path
        if bpe_path is not None:
            model_kwargs["bpe_path"] = bpe_path

        self.model = build_sam3_image_model(**model_kwargs)
        self.processor = Sam3Processor(self.model, device=device, confidence_threshold=confidence_threshold)
        self._cache: dict = {}

    def clear_cache(self) -> None:
        self._cache.clear()

    def release(self) -> None:
        """Drop the weights so the GPU is free until the next query."""
        self._cache.clear()
        self.processor = None
        self.model = None
        self._flush_gpu()

    @staticmethod
    def _flush_gpu() -> None:
        """Return PyTorch's unused caching-allocator blocks to the driver."""
        import gc

        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _to_pil(image) -> "Image.Image":
        if isinstance(image, Image.Image):
            return image
        if isinstance(image, np.ndarray):
            return Image.fromarray(image)
        raise TypeError(f"Unsupported image type: {type(image)}")

    # bbox is a coarse prior: verify with a small margin, search the fallback
    # crop with a full bbox-size margin (100% per side).
    VERIFY_BOX_MARGIN = 0.20
    FALLBACK_BOX_MARGIN = 1.0
    MIN_MASK_IMAGE_RATIO = 2e-4
    MAX_MASK_IMAGE_RATIO = 0.60
    MIN_MASK_BOX_RATIO = 0.01
    MAX_MASK_BOX_RATIO = 20.0

    def _segment_text(self, image, text_query: str) -> dict:
        self._flush_gpu()
        state = None
        try:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
                state = self.processor.set_image(image)
                state = self.processor.set_text_prompt(text_query, state)
            res = _extract_best(state.get("masks", None), state.get("scores", None))
        finally:
            state = None
            self._flush_gpu()
        res.setdefault("box_overlap", 0.0)
        return res

    def segment(self, image, text_query: str, box=None, cache_key: Optional[tuple] = None) -> dict:
        """Segment `text_query`; `box` is a coarse VLM prior, not a hard mask.

        Flow:
          1. text-only SAM3 on the full image;
          2. verify the mask against the box: mask/box center agreement,
             non-empty intersection with an expanded box, plausible area;
          3. if verification fails, run text-only SAM3 on a crop expanded by
             100% of the box size per side, then paste the mask back.
        Returns {'best_mask', 'best_score', 'box_overlap', 'mask_box_iou',
                 'mode', 'verify'}.
        """
        box = _norm_xyxy(box) if box is not None else None
        ck = cache_key if box is None else (cache_key, tuple(round(v, 4) for v in box))
        if ck is not None and ck in self._cache:
            return self._cache[ck]

        image = self._to_pil(image)
        w, h = image.size
        shape = (h, w)

        # ── 1) text-only, then verify against the VLM box ────────────
        res = self._segment_text(image, text_query)
        res["mode"] = "text"
        res["mask_box_iou"] = 0.0
        if res.get("best_mask") is not None:
            if box is None:
                self._cache[ck] = res
                return res
            check = _mask_matches_box(res["best_mask"], box, shape, self.VERIFY_BOX_MARGIN)
            mb = _mask_bbox_norm(res["best_mask"], shape)
            res["mask_box_iou"] = _iou_xyxy(mb, box) if mb else 0.0
            res["box_overlap"] = check["box_overlap"]
            res["verify"] = check
            if check["ok"]:
                res["mode"] = "text_verified"
                self._cache[ck] = res
                return res
            logger.debug(
                "SAM3 bbox verification failed: center_in_box=%s box_center_in_mask=%s "
                "intersect=%s area_ok=%s mask/img=%.4f mask/box=%.2f",
                check["center_in_box"], check["box_center_in_mask"], check["intersect"],
                check["area_ok"], check["mask_image_ratio"], check["mask_box_ratio"],
            )
        elif box is None:
            self._cache[ck] = res
            return res

        # ── 2) fallback: text-only on a crop expanded 100% around box ─
        if box is not None:
            try:
                crop, off = _crop_around(image, box, margin=self.FALLBACK_BOX_MARGIN)
                r2 = self._segment_text(crop, text_query)
                if r2.get("best_mask") is not None:
                    full = _paste_mask(r2["best_mask"], shape, off)
                    if full.any():
                        box_m = _box_mask(shape, box)
                        mb = _mask_bbox_norm(full, shape)
                        out = {
                            "best_mask": full, "best_score": r2["best_score"],
                            "box_overlap": _mask_in_box(full, box_m),
                            "mask_box_iou": _iou_xyxy(mb, box) if mb else 0.0,
                            "mode": "bbox_crop_fallback",
                        }
                        self._cache[ck] = out
                        return out
            except Exception as e:  # noqa: BLE001
                logger.warning("SAM3 bbox crop fallback failed: %s", e)

        # ── 3) nothing usable ────────────────────────────────────────
        out = dict(_EMPTY_RESULT)
        out.update({"box_overlap": 0.0, "mask_box_iou": 0.0, "mode": "none"})
        self._cache[ck] = out
        return out

    def segment_batch(
        self,
        images: list,
        text_query: str,
        cache_keys: Optional[list] = None,
        max_batch_size: Optional[int] = None,
    ) -> list:
        """Batch-segment images with the same query.

        Robust implementation: sequential per image in chunks (SAM3 native
        batching in MoM can be added when the installed sam3 exposes it).
        Returns one {'best_mask','best_score'} per input image."""
        n = len(images)
        if n == 0:
            return []
        if cache_keys is not None and len(cache_keys) != n:
            raise ValueError("cache_keys must match images length")

        bs = max_batch_size or self.batch_size or n
        results: list = [dict(_EMPTY_RESULT) for _ in range(n)]
        for start in range(0, n, bs):
            for i in range(start, min(start + bs, n)):
                ck = cache_keys[i] if cache_keys is not None else None
                if ck is not None and ck in self._cache:
                    results[i] = self._cache[ck]
                    continue
                results[i] = self.segment(images[i], text_query, cache_key=ck)
        return results
