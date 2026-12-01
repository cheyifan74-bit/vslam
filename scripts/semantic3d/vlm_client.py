"""Minimal client for a vLLM-served Qwen3.5-9B (OpenAI-compatible API).

The VLM runs on a remote GPU server; this client only sends query text + RGB
image(s) and parses the short answer. No openai SDK needed (uses requests).

Configure via env or VLMCfg:
  VLM_BASE_URL   e.g. http://GPU_SERVER:8001/v1
  VLM_MODEL      e.g. qwen3.5-9b
  VLM_API_KEY    default "EMPTY" (vLLM ignores it unless --api-key is set)

Quick check:
  python3 scripts/semantic3d/vlm_probe.py --server http://GPU_SERVER:8001/v1 \
      --image some.png --query "a chair"
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import requests

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None  # type: ignore

# MoM-style prompt: presence + visibility 0..10.
VISIBLE_PROMPT = (
    'Is a "{q}" visible in this image? '
    "Reply ONLY: yes/no <visibility 0-10> "
    "0=not visible, 5=small/partially occluded, 10=large and clearly visible"
)



# One call answers both "is it there" and "where": the same decision feeds the
# re-rank (detected/confidence) and SAM3 (bbox), so the two can never disagree.
DETECT_PROMPT = (
    'Is a "{q}" visible in this image? '
    "If yes, also give a tight bounding box around that object.\n"
    "Reply ONLY a JSON object: "
    '{{"detected": true|false, "confidence": 0.0-1.0, '
    '"bbox": [x1,y1,x2,y2] or null, "reason": "<=15 words"}}\n'
    "confidence = how large and unoccluded the object is "
    "(0 = not visible, 1 = large and clearly visible). "
    "bbox is normalized 0..1 (x1<x2, y1<y2). "
    "If there is no match: detected=false, low confidence, bbox=null."
)

def _to_pil(img) -> "Image.Image":
    if Image is None:
        raise RuntimeError("Pillow is required for VLMClient image encoding")
    if isinstance(img, Image.Image):
        return img
    if isinstance(img, (str, Path)):
        return Image.open(str(img)).convert("RGB")
    if isinstance(img, np.ndarray):
        arr = img
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)
    raise TypeError(f"unsupported image type: {type(img)}")


def image_to_data_url(img, max_side: int = 1024) -> str:
    """Encode an image (path / PIL / np) to a PNG data URL, downscaled if large."""
    pil = _to_pil(img)
    if max_side and max(pil.size) > max_side:
        s = max_side / float(max(pil.size))
        pil = pil.resize((max(1, int(pil.width * s)), max(1, int(pil.height * s))))
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def parse_visible(text: str) -> dict:
    """Parse 'yes/no <0-10>' into {response, detected, confidence}.

    Tolerates reasoning models: strips any ``...`` block and reads the LAST
    yes/no (Qwen3.5/Qwen3 write their reasoning before the answer).
    """
    raw = (text or "").strip()
    t = re.sub(r"<think\b[^>]*>.*?</think\s*>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"</?think\b[^>]*>", " ", t, flags=re.IGNORECASE).strip()
    low = t.lower()
    matches = list(re.finditer(r"\b(yes|no)\b", low))
    if not matches:
        return {"response": raw, "detected": False, "confidence": 0.0}
    m = matches[-1]
    detected = m.group(1) == "yes"
    tail = low[m.end():]
    num = re.search(r"\b(\d{1,2})\b", tail)
    if num is None:
        num = re.search(r"\b(\d{1,2})\b", low)
    conf = min(int(num.group(1)), 10) / 10.0 if num else (1.0 if detected else 0.0)
    return {"response": raw, "detected": bool(detected), "confidence": float(conf)}




def parse_detect(text: str, reasoning: str = "") -> dict:
    """Parse the merged detect JSON; falls back to the plain yes/no answer."""
    raw = (text or "").strip()
    obj = None
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            obj = None
    if not isinstance(obj, dict):
        v = parse_visible(raw)
        return {"detected": v["detected"], "confidence": v["confidence"],
                "bbox": None, "reason": "", "response": raw, "reasoning": reasoning}

    det = obj.get("detected")
    if isinstance(det, str):
        det = det.strip().lower() in ("true", "yes", "1")
    try:
        conf = float(obj.get("confidence", 0.0))
    except Exception:  # noqa: BLE001
        conf = 0.0
    bbox = None
    bbox_raw = None
    rb = obj.get("bbox")
    if isinstance(rb, (list, tuple)) and len(rb) == 4:
        try:
            bbox_raw = [float(v) for v in rb]
            # Only 0..1 values are a usable normalized box. Pixel boxes are kept
            # in bbox_raw so the debug image can still draw them.
            if max(bbox_raw) <= 1.0:
                x1, y1, x2, y2 = bbox_raw
                x1, x2 = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
                y1, y2 = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
                if x2 - x1 > 1e-3 and y2 - y1 > 1e-3:
                    bbox = [x1, y1, x2, y2]
        except Exception:  # noqa: BLE001
            bbox = None
            bbox_raw = None
    return {"detected": bool(det), "confidence": max(0.0, min(1.0, conf)),
            "bbox": bbox, "bbox_raw": bbox_raw, "reason": str(obj.get("reason", "")),
            "response": raw, "reasoning": reasoning}


@dataclass
class VLMCfg:
    base_url: str = os.environ.get("VLM_BASE_URL", "http://10.10.110.150:8001/v1")
    model: str = os.environ.get("VLM_MODEL", "qwen3.5-9b")
    api_key: str = os.environ.get("VLM_API_KEY", "EMPTY")
    timeout: float = 60.0
    max_side: int = 1024
    max_tokens: int = 64
    # Reasoning models (Qwen3 / Qwen3.5) think by default; set False to answer
    # Qwen3.5 thinks by default; set False to answer directly.
    enable_thinking: Optional[bool] = True


class VLMClient:
    """Thin OpenAI-compatible chat client for Qwen3.5 (works with any OpenAI-compatible VLM)."""

    def __init__(self, cfg: Optional[VLMCfg] = None):
        self.cfg = cfg or VLMCfg()
        # Filled by every chat() call: the server's reasoning_content when it was
        # started with --reasoning-parser, else "".
        self.last_reasoning: str = ""

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.cfg.api_key}"}

    def health(self) -> bool:
        try:
            r = requests.get(self.cfg.base_url.rstrip("/") + "/models",
                             headers=self._headers(), timeout=10)
            return r.ok
        except Exception:  # noqa: BLE001
            return False

    def chat(self, prompt: str, images: Sequence = (), max_tokens: Optional[int] = None,
             temperature: float = 0.0) -> str:
        content = [{"type": "text", "text": prompt}]
        for im in images:
            content.append({"type": "image_url",
                            "image_url": {"url": image_to_data_url(im, self.cfg.max_side)}})
        budget = max_tokens or self.cfg.max_tokens
        if self.cfg.enable_thinking and budget < 256:
            budget = 1024          # leave room for the reasoning before the answer
        payload = {
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": budget,
            "temperature": temperature,
        }
        if self.cfg.enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(self.cfg.enable_thinking)}
        r = requests.post(self.cfg.base_url.rstrip("/") + "/chat/completions",
                          headers=self._headers(), json=payload, timeout=self.cfg.timeout)
        r.raise_for_status()
        data = r.json()
        msg = data["choices"][0]["message"]
        self.last_reasoning = (msg.get("reasoning_content") or "").strip()
        return msg["content"]

    def query_visible(self, query: str, image) -> dict:
        """Ask whether `query` is visible; returns {response, detected, confidence}."""
        text = self.chat(VISIBLE_PROMPT.format(q=query), [image])
        res = parse_visible(text)
        res["reasoning"] = self.last_reasoning
        return res


    def verify(self, query: str, image) -> dict:
        """Visibility + bbox in one call -> {detected, confidence, bbox, reason}."""
        text = self.chat(DETECT_PROMPT.format(q=query), [image],
                         max_tokens=max(self.cfg.max_tokens, 512))
        return parse_detect(text, reasoning=self.last_reasoning)

    # Backwards-compatible alias: the same single call answers both questions.
    def locate(self, query: str, image) -> dict:
        return self.verify(query, image)

    def rerank(self, query: str, items: Sequence[Tuple[int, object]],
               max_workers: int = 4) -> List[dict]:
        """items: [(image_id, image_path_or_array), ...] -> per-image result dicts."""
        def one(it):
            iid, im = it
            try:
                res = self.verify(query, im)
            except Exception as e:  # noqa: BLE001
                res = {"detected": False, "confidence": 0.0, "bbox": None,
                       "reason": "", "response": f"error: {e}"}
            res["image_id"] = int(iid)
            return res
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
            return list(ex.map(one, items))

