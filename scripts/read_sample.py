from __future__ import annotations

import argparse
from collections.abc import Mapping

import torch
from lerobot.datasets import LeRobotDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read one sample from a LeRobot dataset.")
    parser.add_argument(
        "--repo-id",
        default="lerobot/pusht",
        help="Hugging Face dataset repository ID.",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Global sample index to read.",
    )
    return parser.parse_args()


def describe_value(name: str, value: object) -> None:
    if isinstance(value, torch.Tensor):
        print(f"{name}:")
        print("  type: torch.Tensor")
        print(f"  shape: {tuple(value.shape)}")
        print(f"  dtype: {value.dtype}")

        if value.numel() > 0 and value.is_floating_point():
            print(f"  min: {value.min().item():.6f}")
            print(f"  max: {value.max().item():.6f}")

    elif isinstance(value, Mapping):
        print(f"{name}:")
        print("  type: mapping")
        for key, nested_value in value.items():
            describe_value(f"  {key}", nested_value)

    else:
        print(f"{name}:")
        print(f"  type: {type(value).__name__}")
        print(f"  value: {value}")


def main() -> None:
    args = parse_args()

    print(f"Loading dataset: {args.repo_id}")
    dataset = LeRobotDataset(args.repo_id)

    print("\n== Dataset ==")
    print("repo_id:", dataset.repo_id)
    print("num_samples:", len(dataset))
    print("fps:", dataset.fps)

    print("\n== Reading sample ==")
    print("index:", args.index)

    sample = dataset[args.index]

    print("\n== Sample keys ==")
    for key in sample:
        print("-", key)

    print("\n== Sample values ==")
    for key, value in sample.items():
        describe_value(key, value)

    print("\nSample read passed.")


if __name__ == "__main__":
    main()