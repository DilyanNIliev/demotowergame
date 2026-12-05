#!/usr/bin/env python3
"""Реже лист със спрайтове на бял фон на отделни PNG кадри с прозрачност.
Бялото се маха само ако е свързано с краищата или е голямо празно място (светлите детайли по бронята остават).
  python3 tools/slice_sheet.py лист.jpg assets/ --rows lightning fire ice poison --cols f1 f2 f3 f4 arrow
Изисква Pillow и numpy."""
import argparse, sys, collections
import numpy as np
from PIL import Image, ImageFilter

ap = argparse.ArgumentParser()
ap.add_argument('src'); ap.add_argument('outdir')
ap.add_argument('--rows', nargs='+', required=True); ap.add_argument('--cols', nargs='+', required=True)
ap.add_argument('--prefix', default='sprite_'); ap.add_argument('--minblob', type=int, default=250); ap.add_argument('--bigarea', type=int, default=500)
a = ap.parse_args()

im = Image.open(a.src).convert('RGB'); px = np.asarray(im)
H, W = px.shape[:2]
white = (px.min(axis=2) > 232) & ((px.max(axis=2) - px.min(axis=2)) < 22)
lab = np.zeros((H, W), np.int32); n = 0; bg = np.zeros((H, W), bool)
for y0 in range(H):
    for x0 in range(W):
        if white[y0, x0] and not lab[y0, x0]:
            n += 1; q = collections.deque([(y0, x0)]); lab[y0, x0] = n; cells = []; border = False
            while q:
                y, x = q.popleft(); cells.append((y, x))
                if y in (0, H - 1) or x in (0, W - 1): border = True
                for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < H and 0 <= xx < W and white[yy, xx] and not lab[yy, xx]:
                        lab[yy, xx] = n; q.append((yy, xx))
            if border or len(cells) >= a.bigarea:
                for y, x in cells: bg[y, x] = True
keep = ~bg
# махане на дребен шум (петна от JPEG), по-малък от --minblob пиксела
lab2 = np.zeros((H, W), np.int32); m = 0
for y0 in range(H):
    for x0 in range(W):
        if keep[y0, x0] and not lab2[y0, x0]:
            m += 1; q = collections.deque([(y0, x0)]); lab2[y0, x0] = m; cells = []
            while q:
                y, x = q.popleft(); cells.append((y, x))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        yy, xx = y + dy, x + dx
                        if 0 <= yy < H and 0 <= xx < W and keep[yy, xx] and not lab2[yy, xx]:
                            lab2[yy, xx] = m; q.append((yy, xx))
            if len(cells) < a.minblob:
                for y, x in cells: keep[y, x] = False
alpha = Image.fromarray(np.where(keep, 255, 0).astype(np.uint8))
alpha = alpha.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(.7))
out = im.convert('RGBA'); out.putalpha(alpha)
al = np.asarray(alpha) > 40

def segments(proj, minlen, gap):
    segs = []; start = None; last = None
    for i, v in enumerate(proj):
        if v:
            if start is None: start = i
            last = i
        elif start is not None and i - last > gap:
            if last - start >= minlen: segs.append((start, last + 1))
            start = None
    if start is not None and last - start >= minlen: segs.append((start, last + 1))
    return segs

# разпределяне на свързаните части по редове (според центъра им по височина)
ids = np.unique(lab2[keep]); ids = ids[ids > 0]
cnt = np.bincount(lab2.ravel(), minlength=m + 1).astype(float)
yy, _ = np.indices((H, W)); cy = np.bincount(lab2.ravel(), weights=yy.ravel(), minlength=m + 1) / np.maximum(cnt, 1)
R = len(a.rows); ys = np.nonzero(keep.any(axis=1))[0]; top, bot = ys.min(), ys.max()
proj = keep.sum(axis=1); bounds = []
for i in range(1, R):
    e = top + (bot - top) * i / R; lo, hi = int(e - 30), int(e + 30)
    bounds.append(lo + int(np.argmin(proj[lo:hi])))
bounds = [-1] + bounds + [H + 1]
for r, name in enumerate(a.rows):
    sel = ids[(cy[ids] > bounds[r]) & (cy[ids] <= bounds[r + 1])]
    band = np.isin(lab2, sel) & keep
    cs = segments(band.sum(axis=0) > 0, 30, 6)
    if len(cs) != len(a.cols): sys.exit(f'ред {name}: намерих {len(cs)} колони, очаквани {len(a.cols)}: {cs}')
    ba = Image.fromarray((band * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(.7))
    rowimg = im.convert('RGBA'); rowimg.putalpha(ba)
    for col, (x0, x1) in zip(a.cols, cs):
        sub = rowimg.crop((x0, 0, x1, H)); bb = sub.split()[3].point(lambda v: 255 if v > 20 else 0).getbbox()
        sub = sub.crop(bb)
        sub.save(f'{a.outdir}/{a.prefix}{name}_{col}.png', optimize=True); print(name, col, sub.size)
