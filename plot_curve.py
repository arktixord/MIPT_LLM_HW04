#!/usr/bin/env python3
"""Plot GRPO reward history to reward_curve.png (matplotlib if available, else stdlib PNG)."""
import argparse
import json
import os
import struct
import zlib
from pathlib import Path


def load_history(path, log_path=None):
    rows = []
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "step" in r and "reward" in r:
                rows.append((int(r["step"]), float(r["reward"])))
    if not rows and log_path and Path(log_path).exists():
        for line in Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines():
            if "'reward':" in line and "'step':" in line:
                try:
                    # e.g. {'loss': ..., 'reward': 0.45, 'step': 3}
                    body = line[line.find("{"):line.rfind("}") + 1]
                    d = json.loads(body.replace("'", '"'))
                    if "step" in d and "reward" in d:
                        rows.append((int(d["step"]), float(d["reward"])))
                except Exception:
                    pass
    # Deduplicate steps, keep last value.
    by_step = {}
    for s, r in rows:
        by_step[s] = r
    return sorted(by_step.items())


# ---- minimal PNG fallback ----
def _write_png(path, width, height, pixels):
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        raw.extend(pixels[y])
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 6))
    png += chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def fallback_plot(points, path, width=800, height=450):
    pixels = [bytearray([255, 255, 255] * width) for _ in range(height)]
    left, right, top, bottom = 70, width - 30, 30, height - 50
    def set_pixel(x, y, color=(0, 0, 0)):
        if 0 <= x < width and 0 <= y < height:
            pixels[y][x * 3:(x + 1) * 3] = bytes(color)
    def line(x0, y0, x1, y1, color=(0, 0, 0), thickness=1):
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        while True:
            for tx in range(-(thickness // 2), thickness // 2 + 1):
                for ty in range(-(thickness // 2), thickness // 2 + 1):
                    set_pixel(x0 + tx, y0 + ty, color)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy
    # axes
    line(left, top, left, bottom, (0, 0, 0), 2)
    line(left, bottom, right, bottom, (0, 0, 0), 2)
    if points:
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        if xmax == xmin:
            xmax = xmin + 1
        if ymax == ymin:
            ymax = ymin + 1
        pad = (ymax - ymin) * 0.1
        ymin -= pad
        ymax += pad
        def map_pt(x, y):
            px = left + int((x - xmin) / (xmax - xmin) * (right - left))
            py = bottom - int((y - ymin) / (ymax - ymin) * (bottom - top))
            return px, py
        prev = None
        for x, y in points:
            cur = map_pt(x, y)
            if prev is not None:
                line(prev[0], prev[1], cur[0], cur[1], (30, 110, 200), 3)
            prev = cur
    _write_png(path, width, height, pixels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", default="outputs/grpo_reward_history.jsonl")
    ap.add_argument("--log", default="outputs/logs/train_grpo.log")
    ap.add_argument("--out", default="reward_curve.png")
    args = ap.parse_args()

    points = load_history(args.history, args.log)
    print(f"Loaded {len(points)} reward points")
    if not points:
        print("WARNING: no reward points found; writing empty plot")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
        if points:
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            ax.plot(xs, ys, marker="o", markersize=3, linewidth=1.8, color="#1e6ec8")
        ax.set_xlabel("GRPO step")
        ax.set_ylabel("Mean reward")
        ax.set_title("GRPO reward curve on train tasks")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.out)
        plt.close(fig)
        print(f"Saved matplotlib plot to {args.out}")
    except Exception as exc:
        print(f"matplotlib unavailable ({exc}); using stdlib PNG fallback")
        fallback_plot(points, args.out)
        print(f"Saved fallback plot to {args.out}")


if __name__ == "__main__":
    main()
