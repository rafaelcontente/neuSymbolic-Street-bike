"""Record a terminal demo as an animated GIF from the REAL output of a command (nothing is typed or faked by hand).
Usage (repo root):  pip install pillow && python scripts/make_demo_gif.py
                    python scripts/make_demo_gif.py --cmd "python src/falsify.py --policies pd snn --budget 50 --seed 1"
"""
import argparse, os, re, subprocess, sys, time
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fonts import font, MONO, SANS_BOLD

DEFAULT_CMD = "python src/falsify.py --policies pd snn --budget 50 --seed 1"
BG, FG, DIM, GREEN, RED, ORANGE, BLUE = (13, 17, 28), (220, 226, 240), (120, 132, 160), (61, 220, 132), (255, 93, 93), (255, 154, 31), (110, 170, 255)


def color_for(line):
    if line.startswith("v="):
        return BLUE
    m = re.search(r"falls\s+(\d+)/(\d+)", line)
    if m:
        return GREEN if int(m.group(1)) == 0 else RED
    return FG


def render(lines, W=1000, H=560, size=19, typed=None, cursor=True):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, W, 38], radius=0, fill=(28, 34, 52))
    for i, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        d.ellipse([16 + i * 24, 12, 30 + i * 24, 26], fill=c)
    d.text((W // 2 - 150, 9), "neuSymbolic-Street-bike", font=font(MONO, 16), fill=DIM)
    f, y, lh = font(MONO, size), 56, size + 7
    for text, col in lines:
        d.text((20, y), text, font=f, fill=col); y += lh
    if typed is not None:
        d.text((20, y), "$ " + typed + ("▌" if cursor else ""), font=f, fill=ORANGE)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", default=DEFAULT_CMD)
    ap.add_argument("--out", default="docs/demo.gif")
    ap.add_argument("--max-lines", type=int, default=19)
    a = ap.parse_args()
    t0 = time.time()
    proc = subprocess.run(a.cmd, shell=True, capture_output=True, text=True)
    out = [l.rstrip() for l in proc.stdout.splitlines() if l.strip() and "audit record" not in l and "Warning" not in l]
    print(f"command finished in {time.time() - t0:.1f}s, {len(out)} lines")
    shown = [l[:98] for l in out][: a.max_lines]
    frames, durs, history = [], [], []
    for n in range(0, len(a.cmd) + 1, 3):
        frames.append(render([], typed=a.cmd[:n])); durs.append(60)
    frames.append(render([], typed=a.cmd, cursor=False)); durs.append(500)
    for l in shown:
        history.append((l, color_for(l)))
        frames.append(render(history)); durs.append(180)
    frames.append(render(history)); durs.append(4500)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)
    print("wrote", a.out, f"{os.path.getsize(a.out) / 1024:.0f} KB", len(frames), "frames")


if __name__ == "__main__":
    main()
