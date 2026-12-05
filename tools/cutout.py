#!/usr/bin/env python3
"""Превръща картинка на герой върху плътен фон (напр. зелен екран) в PNG с прозрачност.

Използване:
  python3 tools/cutout.py вход.png assets/sprite_base.png            # автоматично взима цвета на фона от ъглите
  python3 tools/cutout.py вход.png изход.png --key 00ff00 --tol 90    # задаваш цвета на фона

Изисква само Pillow и numpy. Изрязва до рамката на героя и смалява до височина 560px.
Не работи за сложни нарисувани фонове - за тях картинката трябва да е с еднороден фон.
"""
import argparse, numpy as np
from PIL import Image, ImageFilter

ap = argparse.ArgumentParser()
ap.add_argument('src'); ap.add_argument('dst')
ap.add_argument('--key', help='цвят на фона като hex, напр. 00ff00 (по подразбиране: от ъглите)')
ap.add_argument('--tol', type=float, default=70, help='допуск за цвета (по подразбиране 70)')
ap.add_argument('--height', type=int, default=560)
a = ap.parse_args()

im = Image.open(a.src).convert('RGB'); px = np.asarray(im).astype(np.float32)
if a.key:
    k = np.array([int(a.key[i:i+2], 16) for i in (0, 2, 4)], np.float32)
else:
    c = np.array([px[:6, :6], px[:6, -6:], px[-6:, :6], px[-6:, -6:]]).reshape(-1, 3)
    k = np.median(c, axis=0)
d = np.sqrt(((px - k) ** 2).sum(axis=2))
alpha = np.clip((d - a.tol * .6) / (a.tol * .8), 0, 1)           # мек преход по краищата
# премахва зеления/цветен ореол по краищата (despill)
edge = (alpha > 0) & (alpha < 1)
px[edge] = np.clip((px[edge] - (1 - alpha[edge, None]) * k) / np.maximum(alpha[edge, None], .15), 0, 255)
mask = Image.fromarray((alpha * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(.8))
out = im.copy(); out.putalpha(mask)
bb = mask.point(lambda v: 255 if v > 24 else 0).getbbox()
if bb: out = out.crop(bb)
if out.height > a.height: out = out.resize((round(out.width * a.height / out.height), a.height), Image.LANCZOS)
out.save(a.dst, optimize=True); print('готово:', a.dst, out.size)
