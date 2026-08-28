import sys
import importlib.util

print("python:", sys.version)
print("executable:", sys.executable)

for name in [
    "torch",
    "lerobot",
    "gymnasium",
    "tensorflow",
    "tensorflow_datasets",
    "rlds",
]:
    print(f"{name}: {importlib.util.find_spec(name) is not None}")
