from __future__ import annotations

import importlib.metadata
import sys
import platform

import gymnasium as gym
import gym_pusht  # noqa: F401 "no quality assurance"
import lerobot
import torch


def package_version(package_name: str) -> str:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def print_environment_info() -> None:
    print("== Python ==")
    print("version:", sys.version.split()[0])
    print("executable:", sys.executable)
    print("platform:", platform.platform())

    print("\n== Packages ==")
    print("lerobot:", package_version("lerobot"))
    print("gymnasium:", package_version("gymnasium"))
    print("gym-pusht:", package_version("gym-pusht"))
    print("torch:", torch.__version__)

    print("\n== CUDA ==")
    print("cuda_available:", torch.cuda.is_available())
    print("torch_cuda_version:", torch.version.cuda)

    if torch.cuda.is_available():
        print("gpu_count:", torch.cuda.device_count())
        print("gpu_name:", torch.cuda.get_device_name(0))

    print("\n== Python modules ==")
    print("lerobot_path:", lerobot.__file__)
    print("gym_pusht_path:", gym_pusht.__file__)


def inspect_pusht_environment() -> None:
    print("\n== PushT environment ==")

    env_id = "gym_pusht/PushT-v0"
    env = gym.make(env_id, render_mode="rgb_array")

    try:
        observation, info = env.reset(seed=42)

        print("env_id:", env_id)
        print("observation_space:", env.observation_space)
        print("action_space:", env.action_space)
        print("observation_type:", type(observation).__name__)

        if hasattr(observation, "shape"):
            print("observation_shape:", observation.shape)

        action = env.action_space.sample()
        next_observation, reward, terminated, truncated, step_info = env.step(action)

        print("sample_action:", action)
        print("next_observation_type:", type(next_observation).__name__)
        print("reward:", reward)
        print("terminated:", terminated)
        print("truncated:", truncated)
        print("step_info:", step_info)

        if hasattr(next_observation, "shape"):
            print("next_observation_shape:", next_observation.shape)

    finally:
        env.close()


def main() -> None:
    print_environment_info()
    inspect_pusht_environment()
    print("\nEnvironment check passed.")


if __name__ == "__main__":
    main()
