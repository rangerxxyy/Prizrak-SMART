#!/usr/bin/env python3
"""Stage 1 audit script for LightGBM Model.bin files used by Prizrak-Core SMART."""

import argparse
import os
import re
import statistics
import sys
from collections import Counter


def parse_model_text(path: str):
    size_bytes = os.path.getsize(path)
    header = {}
    trees = []
    current_tree = None
    in_transforms = False
    transforms_lines = []

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line == "[transforms]":
                in_transforms = True
            if in_transforms:
                transforms_lines.append(line)
                if line == "[/transforms]":
                    in_transforms = False
                continue

            if line.startswith("Tree="):
                if current_tree is not None:
                    trees.append(current_tree)
                current_tree = {"index": int(line.split("=", 1)[1])}
                continue

            if current_tree is None:
                if "=" in line:
                    k, v = line.split("=", 1)
                    header[k] = v
            else:
                if "=" in line:
                    k, v = line.split("=", 1)
                    if k in ("num_leaves", "num_cat", "shrinkage", "split_feature", "split_gain", "leaf_value", "left_child", "right_child"):
                        current_tree[k] = v

    if current_tree is not None:
        trees.append(current_tree)

    return size_bytes, header, trees, transforms_lines


def tree_max_depth(left_children, right_children) -> int:
    if not left_children:
        return 0

    def dfs(node: int) -> int:
        if node < 0:
            return 0
        return 1 + max(dfs(left_children[node]), dfs(right_children[node]))

    return dfs(0)


def main():
    parser = argparse.ArgumentParser(description="Audit a LightGBM Model.bin file")
    parser.add_argument("model_path", help="Path to Model.bin or Model-large.bin")
    args = parser.parse_args()

    size_bytes, header, trees, transforms_lines = parse_model_text(args.model_path)
    feature_names = header.get("feature_names", "").split()
    monotone = header.get("monotone_constraints", "").split()

    leaves_counts = []
    depths = []
    split_counts = Counter()
    split_gains = Counter()
    leaf_values = []

    for t in trees:
        nl = int(t.get("num_leaves", 0))
        leaves_counts.append(nl)

        if "left_child" in t and "right_child" in t and t["left_child"]:
            lc = [int(x) for x in t["left_child"].split()]
            rc = [int(x) for x in t["right_child"].split()]
            depths.append(tree_max_depth(lc, rc))

        if "split_feature" in t and t["split_feature"]:
            sf = [int(x) for x in t["split_feature"].split()]
            sg = [float(x) for x in t.get("split_gain", "").split()] if t.get("split_gain") else []
            for i, fidx in enumerate(sf):
                split_counts[fidx] += 1
                if i < len(sg):
                    split_gains[fidx] += sg[i]

        if "leaf_value" in t and t["leaf_value"]:
            leaf_values.extend(float(x) for x in t["leaf_value"].split())

    total_splits = sum(split_counts.values())
    total_gain = sum(split_gains.values()) or 1.0

    print(f"=== MODEL AUDIT: {os.path.basename(args.model_path)} ===")
    print(f"File size:      {size_bytes:,} bytes ({size_bytes / (1024*1024):.2f} MiB)")
    print(f"Version:        {header.get('version', 'unknown')}")
    print(f"Objective:      {header.get('objective', 'unknown')}")
    print(f"Max feature id: {header.get('max_feature_idx', 'unknown')} ({len(feature_names)} features)")
    print(f"Tree count:     {len(trees)}")
    if leaves_counts:
        print(f"Leaves/tree:    min={min(leaves_counts)}, median={statistics.median(leaves_counts):.1f}, max={max(leaves_counts)}, total={sum(leaves_counts):,}")
    if depths:
        print(f"Tree depth:     min={min(depths)}, median={statistics.median(depths):.1f}, max={max(depths)}")
    print(f"Total splits:   {total_splits:,}")
    if leaf_values:
        print(f"Leaf values:    min={min(leaf_values):.4f}, max={max(leaf_values):.4f}")
    print(f"Has [transforms]: {bool(transforms_lines)} ({len(transforms_lines)} lines)")

    print("\n=== FEATURE IMPORTANCE (sorted by total gain %) ===")
    print(f"{'Idx':>3}  {'Feature':<26} {'Mono':>4}  {'Splits':>8} {'Split%':>7}  {'Gain%':>7}")
    rows = []
    for idx, name in enumerate(feature_names):
        sc = split_counts[idx]
        sg = split_gains[idx]
        mc = monotone[idx] if idx < len(monotone) else "0"
        rows.append((sg / total_gain * 100.0, idx, name, mc, sc, sc / max(1, total_splits) * 100.0))

    for gain_pct, idx, name, mc, sc, split_pct in sorted(rows, reverse=True):
        print(f"{idx:>3}  {name:<26} {mc:>4}  {sc:>8,} {split_pct:>6.2f}%  {gain_pct:>6.2f}%")

    hash_indices = [i for i, n in enumerate(feature_names) if n.endswith("_hash")]
    hash_split_pct = sum(split_counts[i] for i in hash_indices) / max(1, total_splits) * 100.0
    hash_gain_pct = sum(split_gains[i] for i in hash_indices) / total_gain * 100.0
    print(f"\nHash features ({', '.join(feature_names[i] for i in hash_indices)}):")
    print(f"  Combined splits: {hash_split_pct:.2f}% | Combined gain: {hash_gain_pct:.2f}%")


if __name__ == "__main__":
    main()
