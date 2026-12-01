"""Grok (xAI) based re-ranking of semantic keyframe candidates.

xAI's API is OpenAI-compatible (https://api.x.ai/v1), so this reuses
`requests` + the image data-URL encoder from vlm_client. Unlike a hard
yes/no filter, it returns a calibrated confidence and fuses it with the
SigLIP retrieval score so a small-object miss by the VLM cannot veto a
good retrieval hit.

Env:
  XAI_API_KEY   (required)   xai-...
  XAI_BASE_URL  default https://api.x.ai/v1
  GROK_MODEL    default grok-4-fast   (pick a *vision* model from /v1/models)
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from vlm_client import image_to_data_url  # reuse PNG data-url encoder
except Exception:  # pragma: no cover
    image_to_data_url = None  # type: ignore

JSON_PROMPT = (
    "You are an image retrieval verifier.\n"
    'User query: "{query}"\n'
    "Look at the image (consider small and partially occluded objects too). "
    "Does the image contain an object matching the query intent "
    "(exact wording need not appear)?\n"
    'Reply ONLY a JSON object: '
    '{{"detected": true|false, "confidence": 0.0-1.0, '
    '"bbox": [x1,y1,x2,y2] or null, "reason": "<=20 words"}}.\n'
    "bbox coordinates are normalized 0..1. If absent: detected=false, "
    "confidence low, bbox=null."
)


@dataclass
class GrokCfg:
    api_key: str = os.environ.get("XAI_API_KEY", "")
    base_url: str = os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1")
    model: str = os.environ.get("GROK_MODEL", "grok-4-fast")
    timeout: float = 60.0
    max_side: int = 1280
    max_tokens: int = 220
    retries: int = 4


def _parse_json(text: str) -> Optional[dict]:
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None


class GrokClient:
    def __init__(self, cfg: Optional[GrokCfg] = None):
        self.cfg = cfg or GrokCfg()
        if not self.cfg.api_key:
            raise RuntimeError("XAI_API_KEY is not set (needed for the Grok API)")

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.cfg.api_key}", "Content-Type": "application/json"}

    def list_models(self) -> List[str]:
        r = requests.get(self.cfg.base_url.rstrip("/") + "/models", headers=self._headers(), timeout=15)
        r.raise_for_status()
        return [m.get("id", "") for m in r.json().get("data", [])]

    def _post(self, payload: dict) -> dict:
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        last = None
        for attempt in range(self.cfg.retries):
            try:
                r = requests.post(url, headers=self._headers(), json=payload, timeout=self.cfg.timeout)
                if r.status_code in (429, 500, 502, 503, 504):
                    last = f"HTTP {r.status_code}: {r.text[:160]}"
                    time.sleep(min(2 ** attempt, 10))
                    continue
                r.raise_for_status()
                return r.json()
            except requests.RequestException as e:  # noqa: PERF203
                last = str(e)
                time.sleep(min(2 ** attempt, 10))
        raise RuntimeError(f"Grok request failed after retries: {last}")

    def score(self, query: str, image) -> dict:
        """Return {detected, confidence, bbox, reason, response} for one image."""
        if image_to_data_url is None:
            raise RuntimeError("vlm_client.image_to_data_url unavailable (need Pillow)")
        prompt = JSON_PROMPT.format(query=query)
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_to_data_url(image, self.cfg.max_side)}},
        ]
        payload = {
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": self.cfg.max_tokens,
            "temperature": 0.0,
        }
        try:
            data = self._post({**payload, "response_format": {"type": "json_object"}})
        except Exception:  # noqa: BLE001  (some models reject response_format)
            data = self._post(payload)
        text = data["choices"][0]["message"]["content"]
        parsed = _parse_json(text) or {}
        detected = parsed.get("detected", False)
        if isinstance(detected, str):
            detected = detected.strip().lower() in ("true", "yes", "1")
        try:
            conf = float(parsed.get("confidence", 0.0))
        except Exception:  # noqa: BLE001
            conf = 0.0
        return {
            "detected": bool(detected),
            "confidence": max(0.0, min(1.0, conf)),
            "bbox": parsed.get("bbox"),
            "reason": parsed.get("reason", ""),
            "response": text,
        }

    def rerank(
        self,
        query: str,
        items: Sequence[Tuple[int, object]],
        siglip_scores: Optional[Dict[int, float]] = None,
        top_k: int = 5,
        alpha: float = 0.5,
        max_workers: int = 4,
        min_siglip_keep: float = 0.0,
    ) -> List[dict]:
        """Score candidates with Grok, fuse with SigLIP, return ranked top_k.

        items: [(image_id, image_path_or_array), ...]
        final_score = alpha * grok_conf + (1-alpha) * siglip_prob
        A VLM 'no' only lowers the score; it does not drop a strong SigLIP hit.
        """
        siglip_scores = siglip_scores or {}

        def one(it):
            iid, im = it
            try:
                res = self.score(query, im)
            except Exception as e:  # noqa: BLE001
                res = {"detected": False, "confidence": 0.0, "bbox": None,
                       "reason": f"error: {e}", "response": ""}
            res["image_id"] = int(iid)
            res["siglip_score"] = float(siglip_scores.get(int(iid), 0.0))
            res["final_score"] = alpha * res["confidence"] + (1 - alpha) * res["siglip_score"]
            return res

        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
            results = list(ex.map(one, items))

        kept = [r for r in results
                if r["detected"] or r["siglip_score"] >= min_siglip_keep]
        kept.sort(key=lambda r: r["final_score"], reverse=True)
        return kept[:top_k] if top_k else kept


def _main(argv=None) -> None:
    import argparse
    import glob

    ap = argparse.ArgumentParser(description="Grok re-ranking test")
    ap.add_argument("--query", required=True)
    ap.add_argument("--map", default="")
    ap.add_argument("--image-id", type=int, default=None)
    ap.add_argument("--image", default="")
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--list-models", action="store_true")
    args, _ = ap.parse_known_args(argv)

    cfg = GrokCfg()
    if args.model:
        cfg.model = args.model
    if args.api_key:
        cfg.api_key = args.api_key
    c = GrokClient(cfg)
    if args.list_models:
        print("\n".join(c.list_models()))
        return

    img = args.image
    if not img and args.map and args.image_id is not None:
        cands = sorted(glob.glob(str(Path(args.map) / "images" / "left_rgb" / f"{args.image_id:06d}_*.png")))
        img = cands[0] if cands else ""
    if not img:
        raise SystemExit("need --image or --map+--image-id")

    res = c.score(args.query, img)
    print(f"[grok] model={cfg.model} image={img}")
    print(f"[grok] detected={res['detected']} confidence={res['confidence']:.2f} "
          f"bbox={res['bbox']} reason={res['reason']!r}")
    print(f"[grok] raw: {res['response'][:200]}")


if __name__ == "__main__":
    _main()
