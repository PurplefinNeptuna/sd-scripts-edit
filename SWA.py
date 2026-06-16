#!/usr/bin/env python3

import os
import glob
import argparse
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def get_safetensor_files(directory, extension=".safetensors"):
    search_pattern = os.path.join(directory, f"*{extension}")
    files = sorted(glob.glob(search_pattern))

    if not files:
        raise FileNotFoundError(
            f"No {extension} files found in '{directory}'"
        )

    print(f"Found {len(files)} checkpoint files.")
    return files


def average_loras(file_paths, output_path):
    print(f"Averaging {len(file_paths)} LoRA checkpoints...")

    summed_weights = {}
    original_dtypes = {}
    metadata_to_save = None

    for i, file_path in enumerate(file_paths):
        print(
            f"[{i + 1}/{len(file_paths)}] Loading: "
            f"{os.path.basename(file_path)}"
        )

        with safe_open(file_path, framework="pt", device="cpu") as f:
            # Keep metadata from the last checkpoint
            if i == len(file_paths) - 1:
                metadata_to_save = f.metadata()

            for key in f.keys():
                tensor = f.get_tensor(key)

                if i == 0:
                    original_dtypes[key] = tensor.dtype

                tensor = tensor.to(torch.float32)

                if key not in summed_weights:
                    summed_weights[key] = tensor
                else:
                    summed_weights[key] += tensor

    num_files = len(file_paths)

    averaged_weights = {
        k: (v / num_files).to(original_dtypes[k])
        for k, v in summed_weights.items()
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    print(f"Saving averaged LoRA to: {output_path}")
    save_file(
        averaged_weights,
        output_path,
        metadata=metadata_to_save
    )

    print("Done!")


def main():
    parser = argparse.ArgumentParser(
        description="Average all LoRA safetensors in a directory."
    )

    parser.add_argument(
        "input_dir",
        help="Directory containing .safetensors files"
    )

    parser.add_argument(
        "output_file",
        help="Output .safetensors filename"
    )

    args = parser.parse_args()

    files = get_safetensor_files(args.input_dir)

    print("\nFiles to average:")
    for f in files:
        print(f"  {os.path.basename(f)}")

    print()
    average_loras(files, args.output_file)


if __name__ == "__main__":
    main()
