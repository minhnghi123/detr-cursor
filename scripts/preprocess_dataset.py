"""
scripts/preprocess_dataset.py
Pre-extract and cache frames from all VSL videos to speed up training.
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

from tqdm import tqdm

from vsl.data.dataset import load_label_csv
from vsl.data.video_utils import extract_frames

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-extract VSL video frames to disk cache.")
    parser.add_argument("--video-dir", default="Dataset/Videos", help="Directory of .mp4 files")
    parser.add_argument("--label-csv", default="Dataset/Labels/label.csv")
    parser.add_argument("--cache-dir", default="cache/frames")
    parser.add_argument("--n-frames", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--max-videos", type=int, default=None, help="Limit for smoke testing")
    args = parser.parse_args()

    video_dir = Path(args.video_dir)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    df = load_label_csv(args.label_csv)
    if args.max_videos:
        df = df.head(args.max_videos)

    n_ok, n_fail = 0, 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting frames"):
        video_name = row["video"]
        video_path = video_dir / video_name

        import hashlib
        key = f"{video_name}|{args.n_frames}|{args.img_size}"
        digest = hashlib.md5(key.encode()).hexdigest()[:12]
        stem = Path(video_name).stem
        cache_path = cache_dir / f"{stem}_{digest}.pkl"

        if cache_path.exists():
            continue

        try:
            frames = extract_frames(video_path, args.n_frames, args.img_size)
            with open(cache_path, "wb") as f:
                pickle.dump(frames, f, protocol=pickle.HIGHEST_PROTOCOL)
            n_ok += 1
        except Exception as e:
            logger.warning("Failed: %s — %s", video_name, e)
            n_fail += 1

    logger.info("Done. Cached: %d | Failed: %d", n_ok, n_fail)


if __name__ == "__main__":
    main()
