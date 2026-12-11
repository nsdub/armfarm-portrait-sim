"""The Portrait demo: webcam photo, plan, draw it with the simulated arm in MuJoCo, show the result, PASS/FAIL.

    ./run                     opens Chrome: countdown, webcam photo, live drawing, side by side; PASS/FAIL here
    ./run --no-camera         use the bundled sample face instead of the webcam
    ./run --photo face.jpg    draw this photo
    ./run --no-show           do not open the result and the video (for a headless check)

Writes out/photo.jpg, out/drawing.png, out/side_by_side.png and out/drawing.mp4 (the arm drawing, with the
ink appearing as it goes). Exit code 0 on PASS, 1 on FAIL.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import portrait, sim

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
SAMPLE = Path(__file__).resolve().parent / "assets" / "sample-face.jpg"
WIDTH_MM = 120
MAX_POINTS = 350
PLAYBACK = 5  # the page shows the simulation this many times faster than real time


def say(text):
    print(text, flush=True)


def take_photo():
    """A webcam frame after a printed 3-2-1 countdown, or None if the camera is refused or missing."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return None
    for _ in range(10):  # let the exposure settle
        cap.read()
    for n in (3, 2, 1):
        say(f"Taking your picture in {n}…")
        t = time.time()
        while time.time() - t < 1:
            cap.read()
    ok, frame = cap.read()
    cap.release()
    say("Click!" if ok else "The camera gave no picture.")
    return frame if ok and frame is not None and frame.mean() > 3 else None


def ink_image(ink, size=600):
    img = np.full((size, size, 3), 255, np.uint8)
    s = size / WIDTH_MM
    for line in ink:
        if len(line) < 2:
            continue
        px = np.array([[(u + WIDTH_MM / 2) * s, (WIDTH_MM / 2 - v) * s] for u, v in line], np.int32)
        cv2.polylines(img, [px], False, (20, 20, 20), 2, cv2.LINE_AA)
    return img


def side_by_side(photo, drawing, h=600):
    ph = cv2.resize(photo, (int(photo.shape[1] * h / photo.shape[0]), h))
    dr = cv2.resize(drawing, (h, h))
    pad = np.full((h, 20, 3), 255, np.uint8)
    img = np.hstack([ph, pad, dr])
    bar = np.full((50, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, "your photo", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(bar, "drawn by the simulated arm", (ph.shape[1] + 30, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    return np.vstack([bar, img])


def show(path):
    if sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=False)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="./run", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--photo", help="draw this photo instead of taking one")
    ap.add_argument("--no-camera", action="store_true", help="draw the bundled sample face")
    ap.add_argument("--no-show", action="store_true", help="open nothing; just write the files and print PASS/FAIL")
    ap.add_argument("--no-video", action="store_true", help="skip the mp4 (faster)")
    ap.add_argument("--terminal-camera", action="store_true", help="take the photo with OpenCV here, not in Chrome")
    a = ap.parse_args(argv)
    OUT.mkdir(exist_ok=True)

    page = None
    photo = None
    if a.photo:
        photo = cv2.imread(a.photo)
        if photo is None:
            sys.exit(f"cannot read {a.photo}")
    elif a.terminal_camera:
        photo = take_photo()
    elif a.no_camera:
        photo = cv2.imread(str(SAMPLE))
    if not a.no_show:
        # every shown run happens in the page: the countdown and webcam photo, the drawing live, the side by side
        from .web import Page

        page = Page()
        page.set(photo_given=photo is not None)
        say(f"Opening {page.url} in Chrome." + ("" if photo is not None else " Allow the camera there."))
        if sys.platform == "darwin":
            r = subprocess.run(["open", "-a", "Google Chrome", page.url], check=False)
            if r.returncode:
                subprocess.run(["open", page.url], check=False)
    elif photo is None:
        sys.exit("--no-show needs --photo PATH or --no-camera: the webcam photo is taken in the page")
    if page and photo is None:
        say("Taking your picture in 3… 2… 1… (in the browser window)")
        page.photo.wait()
        if page.photo_bytes:
            photo = cv2.imdecode(np.frombuffer(page.photo_bytes, np.uint8), cv2.IMREAD_COLOR)
            say("Click! Got your photo.")
    if photo is None:
        say("FAIL: no photo from the camera")
        return 1
    cv2.imwrite(str(OUT / "photo.jpg"), photo)

    say("Preparing to draw your picture…")
    if page:
        page.set(message="Preparing to draw your picture…")
    strokes, found = portrait.portrait_strokes(photo, WIDTH_MM, MAX_POINTS)
    if not strokes:
        say("FAIL: no lines found in the photo")
        return 1
    say(f"{len(strokes)} strokes planned ({'face found' if found else 'no face found: drawing the centre'}).")

    cell = sim.Cell()
    writer, look = None, None
    if not a.no_video or page:
        from .look import Look, W, H

        look = Look(cell)
    if not a.no_video:
        writer = cv2.VideoWriter(str(OUT / "drawing.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))

    def frame(ink):
        img = look.frame(ink)
        if writer:
            writer.write(img)
        if page:  # the page shows it live, so keep to real time
            lag = cell.d.time / PLAYBACK - (time.time() - t0)
            if lag > 0:
                time.sleep(lag)
            ok_, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            with page.lock:
                page.live = buf.tobytes()

    def progress(i, n):
        if i % 10 == 0 or i == n:
            say(f"  stroke {i} of {n}")
        if page:
            page.set(message=f"Drawing your picture: stroke {i} of {n}")

    t0 = time.time()
    say("Drawing in the MuJoCo simulator…")
    ink, samples = sim.draw(cell, strokes, on_frame=frame if (writer or page) else None, progress=progress)
    if writer:
        writer.release()
    ok, stats = sim.judge(samples)
    drawing = ink_image(ink)
    cv2.imwrite(str(OUT / "drawing.png"), drawing)
    pair = side_by_side(photo, drawing)
    cv2.imwrite(str(OUT / "side_by_side.png"), pair)
    (OUT / "result.json").write_text(json.dumps({"pass": ok, "strokes": len(strokes), **stats,
                                                 "sim_seconds": round(float(cell.d.time), 1),
                                                 "wall_seconds": round(time.time() - t0, 1)}, indent=2))
    say(f"Saved {OUT / 'side_by_side.png'}" + (f" and {OUT / 'drawing.mp4'}" if writer else ""))
    line = (f"{'PASS' if ok else 'FAIL'}: {stats['points']} pen-down points, worst {stats['worst_xy_mm']} mm off the "
        f"planned line (limit {stats['xy_tol_mm']}), worst {stats['worst_z_mm']} mm off the paper "
        f"(limit {stats['z_tol_mm']}), {len(strokes)} strokes in {cell.d.time:.0f} s of sim time")
    if page:
        with page.lock:
            page.result = cv2.imencode(".png", pair)[1].tobytes()
        plain = (f"The pen stayed within {stats['worst_xy_mm']:.1f} mm of every planned line ({stats['xy_tol_mm']:g} mm "
                 f"allowed) across {len(strokes)} strokes." if ok else
                 f"The pen strayed {stats['worst_xy_mm']:.1f} mm from a planned line ({stats['xy_tol_mm']:g} mm allowed).")
        page.set(message=f"Done. Saved {OUT / 'side_by_side.png'}", done=True, **{"pass": ok}, verdict=line, plain=plain)
        time.sleep(1.5)  # let the page fetch the result
    say(line)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
