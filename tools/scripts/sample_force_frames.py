#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Pick a few force frames per source from a frame manifest of the NN-xTB corpora.

The frames of one trajectory file, or the points of one dissociation curve, are much
alike; a fit that pays two SCF per force direction gains more from many systems than from
many frames of one. `--per-group N` keeps N frames of every group in a fixed hashed order.
A group is the frame's provenance token without its trailing frame index (`...:17`) and
without a curve point (`_1.00_`).
"""
import argparse
import hashlib
import pathlib
import re


def frames(path):
    lines = path.read_text().splitlines()
    cursor = 0
    while cursor < len(lines):
        nat = int(lines[cursor])
        yield lines[cursor + 1].split()[-1], lines[cursor:cursor + 2 + nat]
        cursor += 2 + nat


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path, help="a new directory")
    parser.add_argument("--per-group", required=True, type=int)
    args = parser.parse_args()
    groups = {}
    for token, block in frames(args.frames):
        group = re.sub(r":\d+$", "", re.sub(r"_\d\.\d+(?=_)", "", token))
        groups.setdefault(group, []).append((hashlib.sha256(f"2026:{token}".encode()).hexdigest(), block))
    args.output.mkdir(parents=True)
    count = 0
    with (args.output / "frames.xyz").open("w") as out:
        for group in sorted(groups):
            for _, block in sorted(groups[group])[:args.per_group]:
                out.write("\n".join(block) + "\n")
                count += 1
    (args.output / "manifest.toml").write_text(
        f'[dataset]\nname="{args.output.name}"\nkind="frame"\nframes="frames.xyz"\n')
    print(f"{count} frames of {len(groups)} groups")


if __name__ == "__main__":
    main()
