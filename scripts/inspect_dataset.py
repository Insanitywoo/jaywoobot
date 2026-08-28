from __future__ import annotations

import argparse
import json

from lerobot.datasets import LeRobotDatasetMetadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect a LeRobot dataset metadata.")
    parser.add_argument(
        "--repo-id",
        default="lerobot/pusht",
        help="Hugging Face dataset repository ID.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional dataset revision.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Loading dataset metadata: {args.repo_id}")
    metadata = LeRobotDatasetMetadata(
        repo_id=args.repo_id,
        revision=args.revision,
    )

    print("\n== Dataset ==")
    print("repo_id:", metadata.repo_id)
    print("root:", metadata.root)
    print("revision:", metadata.revision)

    print("\n== Statistics ==")
    print("fps:", metadata.fps)
    print("total_episodes:", metadata.total_episodes)
    print("total_frames:", metadata.total_frames)
    print("total_tasks:", metadata.total_tasks)

    print("\n== Features ==")
    for feature_name, feature_info in metadata.features.items():
        print(f"{feature_name}:")
        print(f"  {json.dumps(feature_info, indent=4, default=str)}")

    print("\n== Info ==")
    print(json.dumps(metadata.info, indent=2, default=str))

    print("\nDataset metadata inspection passed.")


if __name__ == "__main__":
    main()
