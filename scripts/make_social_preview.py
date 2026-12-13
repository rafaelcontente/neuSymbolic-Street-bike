"""Generate docs/social-preview.png (1280x640, the size GitHub recommends for the repository social preview).
Usage (repo root):  pip install pillow && python scripts/make_social_preview.py
Then upload it in  Settings -> General -> Social preview  (GitHub has no API for this step)."""
import math, os, sys
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fonts import font, SANS_BOLD, SANS, MONO

W, H = 1280, 640
img = Image.new("RGB", (W, H))
px = img.load()
for y in range(H):
    for x in range(W):
        t = (x / W * 0.6 + y / H * 0.4)
        px[x, y] = (int(14 + 10 * (1 - t)), int(20 + 22 * (1 - t)), int(40 + 40 * (1 - t)))
d = ImageDraw.Draw(img, "RGBA")

# --- right side: a leaning bike (rear view) with the STL safety cone
cx, cy = 1105, 545
S = 0.8
d.line([(935, cy), (1262, cy)], fill=(120, 140, 180, 160), width=3)
for ang, col in ((46, (255, 77, 77, 90)), (-46, (255, 77, 77, 90))):
    a = math.radians(ang - 90)
    d.line([(cx, cy), (cx + 215 * math.cos(a), cy + 215 * math.sin(a))], fill=col, width=3)
d.pieslice([cx - 215, cy - 215, cx + 215, cy + 215], -90 - 46, -90 + 46, fill=(61, 220, 132, 28))
roll = math.radians(14)
def rot(px_, py_):
    x, y = px_ - cx, py_ - cy
    return cx + x * math.cos(roll) - y * math.sin(roll), cy + x * math.sin(roll) + y * math.cos(roll)
body = [rot(cx - 38 * S, cy - 40 * S), rot(cx + 38 * S, cy - 40 * S),
        rot(cx + 30 * S, cy - 190 * S), rot(cx - 30 * S, cy - 190 * S)]
d.polygon(body, fill=(196, 30, 42, 255))
hx, hy = rot(cx, cy - 235 * S)
d.ellipse([hx - 21, hy - 21, hx + 21, hy + 21], fill=(235, 235, 240, 255))
hbx = rot(cx, cy - 200 * S)
d.rectangle([hbx[0] - 38, hbx[1] - 5, hbx[0] + 38, hbx[1] + 5], fill=(200, 200, 205, 255))
wx, wy = rot(cx, cy - 14)
d.ellipse([wx - 14, wy - 24, wx + 14, wy + 12], fill=(18, 18, 22, 255))
d.arc([cx - 100, cy - 100, cx + 100, cy + 100], -90, -90 + 14, fill=(255, 154, 31, 255), width=5)
d.text((cx + 28, cy - 118), "roll", font=font(MONO, 20), fill=(255, 154, 31, 255))
d.text((cx - 150, cy - 262), "G( |roll| < 0.8 rad )", font=font(MONO, 21), fill=(61, 220, 132, 255))

# --- left side: text
d.text((70, 120), "NeuroSymbolic", font=font(SANS_BOLD, 76), fill=(255, 255, 255, 255))
d.text((70, 208), "Motorcycle Balance", font=font(SANS_BOLD, 76), fill=(255, 154, 31, 255))
d.text((70, 322), "Spiking neural networks + SAC, guarded by an STL", font=font(SANS, 31), fill=(190, 200, 225, 255))
d.text((70, 364), "runtime safety shield. Falsification and audit trail.", font=font(SANS, 31), fill=(190, 200, 225, 255))
x = 70
for label in ("MuJoCo", "SNN", "SAC", "STL shield", "Python"):
    f = font(MONO, 24); w = d.textlength(label, font=f) + 32
    d.rounded_rectangle([x, 450, x + w, 496], radius=12, fill=(255, 255, 255, 26), outline=(255, 255, 255, 70), width=2)
    d.text((x + 16, 459), label, font=f, fill=(235, 240, 255, 255)); x += w + 14
d.text((70, 560), "github.com/rafaelcontente/neuSymbolic-Street-bike", font=font(MONO, 22), fill=(130, 145, 180, 255))

os.makedirs("docs", exist_ok=True)
img.save("docs/social-preview.png", optimize=True)
print("wrote docs/social-preview.png", img.size)
