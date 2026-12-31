#!/usr/bin/env python3
"""Private router smart_weight_data.csv analyzer for real-world SMART validation."""
import argparse
import csv
import statistics
from collections import Counter


def main():
    ap = argparse.ArgumentParser(description="Analyze real smart_weight_data.csv from Keenetic router")
    ap.add_argument("csv_path")
    args = ap.parse_args()

    weights, sources, nodes = [], Counter(), Counter()
    with open(args.csv_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if len(row) < 40:
                continue
            try:
                w = float(row[-3])
            except ValueError:
                continue
            weights.append(w)
            sources[row[-2]] += 1
            nodes[row[33]] += 1

    print(f"Total samples: {len(weights)}")
    if weights:
        print(f"Weight min={min(weights):.4f} median={statistics.median(weights):.4f} max={max(weights):.4f} below_0.4={sum(1 for w in weights if w < 0.4)/len(weights)*100:.2f}%")
    print("Sources:", dict(sources))
    print("Top 10 nodes:", nodes.most_common(10))


if __name__ == "__main__":
    main()
