"""Collects <output>/<scene>/results.json (written by render.py) into one table.

    python scripts/collect_results.py output/dnerf

PSNR is averaged over the RGB channels; "PSNR(img)" is the PSNR of the whole image.
"""

import json
import os
import sys

COLUMNS = [("psnr_channel", "PSNR", "{:.2f}"), ("psnr", "PSNR(img)", "{:.2f}"), ("ssim", "SSIM", "{:.4f}"),
           ("lpips_vgg", "LPIPS(vgg)", "{:.4f}"), ("lpips_alex", "LPIPS(alex)", "{:.4f}")]


def load(root):
    rows = {}
    for scene in sorted(os.listdir(root)):
        path = os.path.join(root, scene, "results.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            res = json.load(f)
        row = dict(res.get("test", {}))
        row["fps"] = res.get("fps")
        stats = os.path.join(root, scene, "train_stats.json")
        if os.path.exists(stats):
            with open(stats) as f:
                row["minutes"] = json.load(f)["train_minutes"]
        rows[scene] = row
    return rows


def main(root):
    rows = load(root)
    if not rows:
        sys.exit(f"no results.json under {root}")
    header = ["scene"] + [c[1] for c in COLUMNS] + ["FPS", "train min"]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for scene, row in list(rows.items()) + [("mean", None)]:
        if row is None:
            keys = [c[0] for c in COLUMNS] + ["fps", "minutes"]
            row = {k: sum(r[k] for r in rows.values() if r.get(k) is not None) /
                      max(1, sum(r.get(k) is not None for r in rows.values())) for k in keys}
        cells = [fmt.format(row[k]) if row.get(k) is not None else "-" for k, _, fmt in COLUMNS]
        cells += ["{:.0f}".format(row["fps"]) if row.get("fps") else "-",
                  "{:.1f}".format(row["minutes"]) if row.get("minutes") else "-"]
        print("| " + " | ".join([scene] + cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1])
