"""Turn a photo of a face into pen strokes the arm can draw.

Pipeline: find the largest face (OpenCV Haar cascade) and crop around it,
smooth the image while keeping edges, take Canny edges, trace them into
polylines, simplify and drop short ones, then order the strokes so the pen
travels as little as possible between them. Strokes come out in millimetres
on the paper, origin at the drawing centre, +u to the right of the picture
and +v toward its top.
"""

import math

import cv2
import numpy as np


def crop_face(img, margin=0.6):
    """Square crop around the largest face, or a centre square if none is found."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    h, w = gray.shape
    if len(faces):
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        cx, cy, side = x + fw / 2, y + fh / 2 - 0.1 * fh, max(fw, fh) * (1 + 2 * margin)
    else:
        cx, cy, side = w / 2, h / 2, min(w, h)
    side = min(side, w, h)
    x0 = int(min(max(cx - side / 2, 0), w - side))
    y0 = int(min(max(cy - side / 2, 0), h - side))
    return img[y0:y0 + int(side), x0:x0 + int(side)], len(faces) > 0


def line_art(img, size=600, low=40, high=110):
    """Binary edge image of a square crop.

    INTER_AREA is only for shrinking: when enlarging (a face crop from a small
    photo is often 200 px or so) it copies pixels into blocks, and Canny then
    traces the block edges as hundreds of short fragments. Cubic keeps the
    enlarged image smooth.
    """
    grow = max(img.shape[:2]) < size
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC if grow else cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.bilateralFilter(gray, 9, 60, 60)
    return cv2.Canny(gray, low, high)


_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
# Thinning looks at a pixel's 8 neighbours as one byte: bit i is the i-th
# neighbour counter-clockwise from east (E, NE, N, NW, W, SW, S, SE).
_BITS = np.array([[8, 4, 2], [16, 0, 1], [32, 64, 128]], np.float32)


def _thin_tables():
    """For each neighbour byte, whether the centre pixel may be removed in the
    first and in the second pass of Guo and Hall's parallel thinning (as
    stated by Lam, Lee and Suen, 1992). A pixel goes only when that keeps the
    line connected and it is not a line end."""
    bit = (np.arange(256)[:, None] >> np.arange(8)) & 1

    def x(i):
        return bit[:, i % 8].astype(bool)

    crossings = sum(~x(i) & (x(i + 1) | x(i + 2)) for i in (0, 2, 4, 6))
    n1 = sum(x(k) | x(k - 1) for k in (1, 3, 5, 7))
    n2 = sum(x(k) | x(k + 1) for k in (1, 3, 5, 7))
    m = np.minimum(n1, n2)
    simple = (crossings == 1) & (m >= 2) & (m <= 3)
    return simple & ~((x(1) | x(2) | ~x(7)) & x(0)), simple & ~((x(5) | x(6) | ~x(3)) & x(4))


_THIN = _thin_tables()


def thin(edges):
    """Edge image thinned to lines one pixel wide. Canny leaves runs two
    pixels wide and 4-connected corners, where a line pixel has three or four
    neighbours and the tracer has to guess; after thinning only real
    junctions have more than two."""
    on = (edges > 0).astype(np.uint8)
    while True:
        count = int(on.sum())
        for table in _THIN:
            code = cv2.filter2D(on, cv2.CV_32F, _BITS, borderType=cv2.BORDER_CONSTANT).astype(np.uint8)
            on[table[code] & (on > 0)] = 0
        if int(on.sum()) == count:
            return on * 255


def trace(edges, min_len_px=20, eps_px=1.2):
    """Walk the edge image into open polylines (pixel x, y).

    Thins the edges first. Starts each stroke at a line end when one is left
    (a pixel with a single neighbour), so strokes run end to end instead of
    starting mid-line, and follows unvisited neighbours, preferring the one
    closest in angle to the way the last three steps went, so a stroke goes
    straight through a crossing. A stroke that runs into a line already drawn
    ends on it, so junctions and closed loops have no gap.
    """
    on = thin(edges) > 0
    h, w = on.shape
    seen = np.zeros_like(on)

    def nbrs(y, x, done=False):
        for dy, dx in _NB:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and on[yy, xx] and seen[yy, xx] == done:
                yield yy, xx

    ys, xs = np.nonzero(on)
    pix = list(zip(ys.tolist(), xs.tolist()))
    deg = {p: sum(1 for _ in nbrs(*p)) for p in pix}
    starts = [p for p in pix if deg[p] == 1] + [p for p in pix if deg[p] != 1]
    strokes = []
    for p in starts:
        if seen[p]:
            continue
        path = [p]
        seen[p] = True
        while True:
            y, x = path[-1]
            by, bx = path[max(len(path) - 4, 0)]

            def ahead(q):  # cosine between this step and the heading
                dy, dx = q[0] - y, q[1] - x
                return ((y - by) * dy + (x - bx) * dx) / math.hypot(dy, dx)

            cand = list(nbrs(y, x))
            if not cand:
                old = [q for q in nbrs(y, x, done=True) if q not in path[-3:]]
                if old and len(path) > 2:
                    path.append(max(old, key=ahead))
                break
            nxt = max(cand, key=ahead)
            seen[nxt] = True
            path.append(nxt)
        pts = np.array([(x, y) for y, x in path], np.float32).reshape(-1, 1, 2)
        if len(pts) < 2 or cv2.arcLength(pts, False) < min_len_px:
            continue
        if len(path) > 3 and path[-1] == path[0]:  # closed loop: simplify it open, then close it
            s = np.vstack([cv2.approxPolyDP(pts[:-1], eps_px, False)[:, 0, :], pts[0]])
        else:
            s = cv2.approxPolyDP(pts, eps_px, False)[:, 0, :]
        strokes.append(s)
    return strokes


def order(strokes):
    """Greedy nearest-neighbour ordering, reversing a stroke when its end is closer."""
    left = list(strokes)
    out, cur = [], np.array([0.0, 0.0])
    while left:
        best, rev, bd = 0, False, math.inf
        for i, s in enumerate(left):
            for r, p in ((False, s[0]), (True, s[-1])):
                d = float(np.hypot(*(p - cur)))
                if d < bd:
                    best, rev, bd = i, r, d
        s = left.pop(best)
        s = s[::-1] if rev else s
        out.append(s)
        cur = s[-1]
    return out


def to_mm(strokes, size_px, width_mm):
    k = width_mm / size_px
    return [np.column_stack(((s[:, 0] - size_px / 2) * k, (size_px / 2 - s[:, 1]) * k)) for s in strokes]


def _longest_within(strokes, max_points):
    """The longest strokes whose vertices add up to at most max_points."""
    keep, n = [], 0
    for s in sorted(strokes, key=lambda s: -cv2.arcLength(s.reshape(-1, 1, 2).astype(np.float32), False)):
        if n + len(s) <= max_points:
            keep.append(s)
            n += len(s)
    return keep


def portrait_strokes(img, width_mm=150, max_points=900, size=600):
    """Photo (BGR array) to ordered strokes in mm, with at most max_points
    vertices in all, so drawing time stays bounded. Raises the edge threshold
    until the drawing fits; if it still does not when the threshold tops out
    (a busy or noisy photo), or the next step up would leave nothing, keeps
    the longest strokes that fit."""
    crop, found = crop_face(img)
    low, high = 40, 110
    strokes = trace(line_art(crop, size, low, high))
    while sum(len(s) for s in strokes) > max_points and high <= 400:
        low, high = low * 1.2, high * 1.2
        fewer = trace(line_art(crop, size, low, high))
        if not fewer:
            break
        strokes = fewer
    if sum(len(s) for s in strokes) > max_points:
        strokes = _longest_within(strokes, max_points)
    return to_mm(order(strokes), size, width_mm), found


def travel_mm(strokes):
    draw = sum(float(np.sum(np.hypot(*np.diff(s, axis=0).T))) for s in strokes)
    hop = sum(float(np.hypot(*(b[0] - a[-1]))) for a, b in zip(strokes, strokes[1:]))
    return draw, hop


def render(strokes, width_mm, path, px_per_mm=4, color=(20, 20, 20)):
    """Draw strokes (mm) onto white paper and save a PNG preview."""
    n = int(width_mm * px_per_mm * 1.1)
    canvas = np.full((n, n, 3), 255, np.uint8)
    for s in strokes:
        p = np.int32(np.column_stack((n / 2 + s[:, 0] * px_per_mm, n / 2 - s[:, 1] * px_per_mm)))
        cv2.polylines(canvas, [p], False, color, 2, cv2.LINE_AA)
    cv2.imwrite(path, canvas)
