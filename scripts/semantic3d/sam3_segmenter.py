"""SAM3 (Segment Anything Model 3) text-prompted segmentation wrapper.

Aligns with memory-over-maps' sam3_segmenter.py. SAM3 requires CUDA.

Install (one of):
  pip install sam3                                  # PyPI 0.1.4+
  git clone https://github.com/facebookresearch/sam3 && pip install -e sam3   # MoM's path
Model weights: build_sam3_image_model(load_from_HF=True) downloads once.

Returns {'best_mask': (H,W) bool | None, 'best_score': float}.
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


def _xyxy_to_cxcywh(box) -> list:
    x1, y1, x2, y2 = box
    return [(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1]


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


def _extract_best_in_box(mask_data, score_data, box_m) -> dict:
    """Like _extract_best, but rerank candidates by score * box agreement."""
    if mask_data is None or len(mask_data) == 0:
        return dict(_EMPTY_RESULT)
    cands = []
    if isinstance(mask_data, np.ndarray):
        if mask_data.ndim == 4:
            arr = mask_data[:, 0]
        elif mask_data.ndim == 3:
            arr = mask_data
        elif mask_data.ndim == 2:
            arr = mask_data[None]
        else:
            return dict(_EMPTY_RESULT)
    else:
        arr = []
        for m in mask_data:
            if hasattr(m, "cpu"):
                m = m.cpu().numpy()
            m = np.asarray(m).astype(bool)
            while m.ndim > 2:
                m = m[0]
            arr.append(m)
        arr = np.stack(arr) if arr else None
        if arr is None:
            return dict(_EMPTY_RESULT)

    scores = []
    if score_data is not None:
        if hasattr(score_data, "cpu"):
            score_data = score_data.cpu().numpy()
        scores = np.asarray(score_data, dtype=float).reshape(-1).tolist()
    scores = scores or [1.0] * len(arr)

    for m, sc in zip(arr, scores):
        m = np.asarray(m).astype(bool)
        inb = _mask_in_box(m, box_m)
        cands.append((float(sc) * (0.5 + 0.5 * inb), float(sc), inb, m))
    if not cands:
        return dict(_EMPTY_RESULT)
    cands.sort(key=lambda c: c[0], reverse=True)
    _, score, inb, mask = cands[0]
    return {"best_mask": mask, "best_score": score, "box_overlap": inb}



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


def _largest_component_near(mask, box_m):
    """Keep the connected component of `mask` that overlaps `box_m` the most."""
    if mask is None or not mask.any():
        return None
    try:
        from scipy import ndimage
        labels, n = ndimage.label(mask)
    except Exception:  # noqa: BLE001
        return mask
    if n <= 1:
        return mask
    best, best_hit = None, 0
    for i in range(1, n + 1):
        comp = labels == i
        hit = int((comp & box_m).sum())
        if hit > best_hit:
            best, best_hit = comp, hit
    return best if best is not None and best_hit > 0 else None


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

    @staticmethod
    def _to_pil(image) -> "Image.Image":
        if isinstance(image, Image.Image):
            return image
        if isinstance(image, np.ndarray):
            return Image.fromarray(image)
        raise TypeError(f"Unsupported image type: {type(image)}")

    # thresholds for the fallback chain
    FALLBACK_SCORE = 0.3
    MIN_BOX_OVERLAP = 0.3

    def _segment_text(self, image, text_query: str) -> dict:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            state = self.processor.set_image(image)
            state = self.processor.set_text_prompt(text_query, state)
        res = _extract_best(state.get("masks", None), state.get("scores", None))
        res.setdefault("box_overlap", 0.0)
        return res

    def segment(self, image, text_query: str, box=None, cache_key: Optional[tuple] = None) -> dict:
        """Segment `text_query`, using `box` (normalized xyxy) when the VLM gave one.

        Fallback chain:
          1. text + box prompt            -> mask1
          2. crop(box, +10%) + text       -> mask2, pasted back to the full frame
          3. text only + component near box -> mask3
          4. nothing usable               -> empty mask
        Returns {'best_mask', 'best_score', 'box_overlap', 'mode'}.
        """
        box = _norm_xyxy(box) if box is not None else None
        ck = cache_key if box is None else (cache_key, tuple(round(v, 4) for v in box))
        if ck is not None and ck in self._cache:
            return self._cache[ck]

        image = self._to_pil(image)
        attempts = []

        # ── 1) text + geometric prompt ───────────────────────────────
        if box is not None:
            w, h = image.size
            box_m = _box_mask((h, w), box)
            cxcywh = _xyxy_to_cxcywh(box)
            last_err = None
            # bf16 autocast makes add_geometric_prompt hit an op without a bf16
            # kernel ("unsupported ScalarType BFloat16"), so retry in fp32.
            for use_autocast in (True, False):
                try:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                        enabled=use_autocast and self.device.startswith("cuda")):
                        state = self.processor.set_image(image)
                        state = self.processor.set_text_prompt(text_query, state)
                        state = self.processor.add_geometric_prompt(cxcywh, True, state)
                    res = _extract_best_in_box(state.get("masks", None),
                                               state.get("scores", None), box_m)
                    res["mode"] = "box_prompt"
                    mb = (_mask_bbox_norm(res["best_mask"], (h, w))
                          if res.get("best_mask") is not None else None)
                    res["mask_box_iou"] = _iou_xyxy(mb, box) if mb else 0.0
                    attempts.append(res)
                    if (res["best_mask"] is not None
                            and res["best_score"] >= self.FALLBACK_SCORE
                            and res["box_overlap"] >= self.MIN_BOX_OVERLAP):
                        self._cache[ck] = res
                        return res
                    break                      # ran fine, just weak -> next stage
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    logger.debug("SAM3 box prompt failed (autocast=%s): %s", use_autocast, e)
            if last_err is not None and not attempts:
                logger.warning("SAM3 box prompt failed (%s), falling back to crop", last_err)

        # ── 2) crop around the box, segment, paste back ───────────────
        if box is not None:
            try:
                crop, off = _crop_around(image, box)
                r2 = self._segment_text(crop, text_query)
                if r2["best_mask"] is not None:
                    w, h = image.size
                    full = _paste_mask(r2["best_mask"], (h, w), off)
                    box_m = _box_mask((h, w), box)
                    mb = _mask_bbox_norm(full, (h, w))
                    res = {"best_mask": full, "best_score": r2["best_score"],
                           "box_overlap": _mask_in_box(full, box_m), "mode": "crop",
                           "mask_box_iou": _iou_xyxy(mb, box) if mb else 0.0}
                    attempts.append(res)
                    if (res["best_score"] >= self.FALLBACK_SCORE
                            and res["box_overlap"] >= self.MIN_BOX_OVERLAP):
                        self._cache[ck] = res
                        return res
            except Exception as e:  # noqa: BLE001
                logger.warning("SAM3 crop fallback failed: %s", e)

        # ── 3) text only, keep the component nearest the box ─────────
        res3 = self._segment_text(image, text_query)
        res3["mode"] = "text"
        if box is not None and res3["best_mask"] is not None:
            w, h = image.size
            box_m = _box_mask((h, w), box)
            comp = _largest_component_near(res3["best_mask"], box_m)
            if comp is not None:
                res3 = {"best_mask": comp, "best_score": res3["best_score"],
                        "box_overlap": _mask_in_box(comp, box_m), "mode": "component"}
            else:
                res3["mode"] = "text_only_no_box_overlap"
        attempts.append(res3)

        # ── 4) nothing passed the gates -> best attempt or empty ─────
        usable = [a for a in attempts if a.get("best_mask") is not None]
        if not usable:
            out = dict(_EMPTY_RESULT)
            out.update({"box_overlap": 0.0, "mode": "none"})
        else:
            out = max(usable, key=lambda a: (a.get("best_score", 0.0),
                                             a.get("box_overlap", 0.0)))
            out["mode"] = out.get("mode", "text") + "?"   # '?' = failed the gates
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
