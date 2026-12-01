#!/usr/bin/env python3
"""Minimal VLM probe: one image + one query -> yes/no + a description.

Two requests to the same image:
  1. "Is a "<query>" visible in this image? Reply ONLY: yes/no <visibility 0-10>"
  2. "Describe this image in 1-2 sentences, including small or partial objects."

Examples:
  python3 scripts/semantic3d/vlm_probe.py --query "a blue robot" \
      --map /tmp/vslam_map/map --image-id 9

  python3 scripts/semantic3d/vlm_probe.py --query "human mold" \
      --image /tmp/vslam_map/map/images/left_rgb/000023_1795763131929.png

  # another server/model
  python3 scripts/semantic3d/vlm_probe.py --query "human mold" \
      --map /tmp/vslam_map/map --image-id 23 \
      --server http://OTHER_HOST:8001/v1 --model <served-name>
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vlm_client import VISIBLE_PROMPT, VLMClient, VLMCfg  # noqa: E402

DESCRIBE_PROMPT = (
    "Describe this image in 1-2 sentences. Mention the main objects, including "
    "small or partially occluded ones and where they are."
)


def _resolve_image(args) -> str:
    if args.image:
        return args.image
    if args.map and args.image_id is not None:
        pattern = str(Path(args.map) / "images" / "left_rgb" / f"{args.image_id:06d}_*.png")
        found = sorted(glob.glob(pattern))
        if found:
            return found[0]
        raise SystemExit(f"no left_rgb frame for image_id={args.image_id} under {args.map}")
    raise SystemExit("need --image, or --map + --image-id")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="VLM probe: yes/no + description")
    ap.add_argument("--query", required=True)
    ap.add_argument("--image", default="")
    ap.add_argument("--map", default="")
    ap.add_argument("--image-id", type=int, default=None)
    ap.add_argument("--server", default=os.environ.get("VLM_BASE_URL", "http://10.10.110.150:8001/v1"))
    ap.add_argument("--model", default=os.environ.get("VLM_MODEL", "qwen3.5-9b"))
    ap.add_argument("--api-key", default=os.environ.get("VLM_API_KEY", "EMPTY"))
    ap.add_argument("--think", default="on", choices=["default", "on", "off"],
                    help="reasoning models: 'on' thinks first (default)")
    ap.add_argument("--max-side", type=int, default=1024)
    args, _ = ap.parse_known_args(argv)

    image = _resolve_image(args)

    cfg = VLMCfg(base_url=args.server, model=args.model, api_key=args.api_key,
                 max_side=args.max_side)
    if args.think == "off":
        cfg.enable_thinking = False
    elif args.think == "on":
        cfg.enable_thinking = True

    if cfg.enable_thinking:
        cfg.max_tokens = max(cfg.max_tokens, 1024)   # thinking needs room before the answer
    client = VLMClient(cfg)
    print(f"[probe] server = {cfg.base_url}")
    print(f"[probe] model  = {cfg.model}")
    print(f"[probe] image  = {image}")
    print(f"[probe] query  = {args.query!r}")

    t0 = time.time()
    verdict = client.query_visible(args.query, image)
    t_yes = time.time() - t0

    t0 = time.time()
    description = client.chat(DESCRIBE_PROMPT, [image],
                              max_tokens=1024 if cfg.enable_thinking else 220).strip()
    t_desc = time.time() - t0

    print(f"\n[yes/no]  detected={verdict['detected']}  visibility={verdict['confidence']:.1f}  "
          f"latency={t_yes:.2f}s")
    print(f"          raw={verdict['response']!r}")
    print(f"\n[description] latency={t_desc:.2f}s")
    print(f"  {description}")


if __name__ == "__main__":
    main()
