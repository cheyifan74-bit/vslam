#!/usr/bin/env python3
"""Connectivity / round-trip test for the remote Qwen3.5 VLM server.

It sends ONE query + ONE image to the vLLM OpenAI-compatible endpoint and prints
the raw text + parsed result. Use it to confirm the laptop<->server path works
before wiring the VLM into the semantic pipeline.

Examples:
  # explicit image
  python3 scripts/semantic3d/test_vlm.py \
      --server http://GPU_SERVER:8001/v1 \
      --image /tmp/kf.png --query "a chair"

  # pick an RGB keyframe from a map
  python3 scripts/semantic3d/test_vlm.py \
      --server http://GPU_SERVER:8001/v1 \
      --map /tmp/vslam_map/map --image-id 187 --query "a chair"
"""
from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vlm_client import VLMClient, VLMCfg, parse_visible  # noqa: E402


def _resolve_image(args) -> str:
    if args.image:
        return args.image
    if args.map and args.image_id is not None:
        cands = sorted(glob.glob(str(Path(args.map) / "images" / "left_rgb" / f"{args.image_id:06d}_*.png")))
        if cands:
            return cands[0]
        raise SystemExit(f"no left_rgb for image_id={args.image_id} under {args.map}")
    raise SystemExit("need --image or --map + --image-id")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Test remote Qwen3.5 VLM connectivity")
    ap.add_argument("--server", default=None, help="e.g. http://GPU_SERVER:8001/v1")
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--image", default="")
    ap.add_argument("--map", default="")
    ap.add_argument("--image-id", type=int, default=None)
    ap.add_argument("--query", default="a chair")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--max-side", type=int, default=1024,
                    help="downscale long side before sending (0 = keep original)")
    ap.add_argument("--think", default="default", choices=["default", "on", "off"],
                    help="reasoning models (Qwen3/3.5): force thinking on/off")
    args, _ = ap.parse_known_args(argv)

    cfg = VLMCfg()
    if args.server:
        cfg.base_url = args.server
    if args.model:
        cfg.model = args.model
    if args.api_key:
        cfg.api_key = args.api_key
    cfg.max_tokens = args.max_tokens
    cfg.timeout = args.timeout
    cfg.max_side = args.max_side
    if args.think == "off":
        cfg.enable_thinking = False
    elif args.think == "on":
        cfg.enable_thinking = True

    image = _resolve_image(args)
    print(f"[test_vlm] server = {cfg.base_url}")
    print(f"[test_vlm] model  = {cfg.model}")
    print(f"[test_vlm] image  = {image}")
    print(f"[test_vlm] query  = {args.query!r}")

    client = VLMClient(cfg)
    ok = client.health()
    print(f"[test_vlm] /models reachable = {ok}")
    if not ok:
        print("[test_vlm] WARNING: health check failed; will still try a request.")

    t0 = time.time()
    try:
        text = client.chat(f'Is a "{args.query}" visible in this image? '
                           f"Reply ONLY: yes/no <visibility 0-10>.", [image])
    except Exception as e:  # noqa: BLE001
        print(f"[test_vlm] request FAILED: {e}")
        raise SystemExit(1)
    dt = time.time() - t0
    print(f"[test_vlm] latency = {dt:.2f}s")
    print(f"[test_vlm] raw response: {text!r}")
    parsed = parse_visible(text)
    print(f"[test_vlm] parsed: detected={parsed['detected']} "
          f"visibility={parsed['confidence']:.1f}")
    print("[test_vlm] OK — laptop<->VLM round-trip works.")


if __name__ == "__main__":
    main()
