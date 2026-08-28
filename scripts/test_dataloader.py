from __future__ import annotations

import argparse
from collections.abc import Mapping

import torch
from lerobot.datasets import LeRobotDataset
from torch.utils.data import DataLoader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a LeRobot DataLoader smoke test.")
    parser.add_argument(
        "--repo-id",
        default="lerobot/pusht",
        help="Hugging Face dataset repository ID.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Number of samples in one batch.",
    )
    return parser.parse_args()


def describe_batch_value(name: str, value: object) -> None:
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
            describe_batch_value(f"  {key}", nested_value)

    else:
        print(f"{name}:")
        print(f"  type: {type(value).__name__}")
        print(f"  value: {value}")


def main() -> None:
    args = parse_args()

    print(f"Loading dataset: {args.repo_id}")
    dataset = LeRobotDataset(args.repo_id)

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )

    batch = next(iter(dataloader))

    print("\n== Batch ==")
    print("batch_size:", args.batch_size)

    for key, value in batch.items():
        describe_batch_value(key, value)

    print("\n== Shape checks ==")

    # ========== 【!!! 当切换为自己的数据集时，这里必须修改 ==========
    # 下面3条assert是硬编码适配 lerobot/pusht 数据集维度
    # pusht: 图像(3,96,96)，机械臂状态2维，action动作2维
    # 使用自定义数据集：先运行脚本打印出真实shape，把括号内数字替换成你的数据集真实维度
    # ==============================================================
    image = batch["observation.image"]
    state = batch["observation.state"]
    action = batch["action"]

    assert isinstance(image, torch.Tensor)
    assert isinstance(state, torch.Tensor)
    assert isinstance(action, torch.Tensor)

    # assert格式：(batch_size, channel, H, W)
    assert image.shape == (args.batch_size, 3, 96, 96), f"图像维度错误，实际shape:{image.shape}"
    # assert格式：(batch_size, 机械臂状态维度)
    assert state.shape == (args.batch_size, 2), f"state维度错误，实际shape:{state.shape}"
    # assert格式：(batch_size, action动作维度)
    assert action.shape == (args.batch_size, 2), f"action维度错误，实际shape:{action.shape}"
    # ==============================================================

    print("image_shape_ok:", tuple(image.shape))
    print("state_shape_ok:", tuple(state.shape))
    print("action_shape_ok:", tuple(action.shape))
    print("\nDataLoader smoke test passed.")


if __name__ == "__main__":
    main()