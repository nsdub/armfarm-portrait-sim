# armfarm-portrait-sim

A robot arm draws your portrait, in simulation. One command takes your photo with the webcam, turns it into pen
strokes, and a UFactory Lite6 arm in [MuJoCo](https://mujoco.org) draws them on a sheet of paper while you watch.
At the end you see your photo and the drawing side by side, and the terminal prints PASS or FAIL.

## Run it

You need macOS or Linux, Google Chrome, and [uv](https://docs.astral.sh/uv/)
(`curl -LsSf https://astral.sh/uv/install.sh | sh`). uv installs Python 3.12 and the packages on the first run.

```bash
git clone https://github.com/nsdub/armfarm-portrait-sim.git
cd armfarm-portrait-sim
./run
```

What happens:

1. Chrome opens a local page (`http://localhost:<port>/`). It shows your webcam with a countdown,
   "Taking your picture in 3… 2… 1…", and takes the picture.
2. "Preparing to draw your picture…": the photo becomes pen strokes (face crop, edges, traced lines).
3. The simulated arm draws them. The page shows the MuJoCo scene and the ink appearing as the pen moves.
4. The page shows your photo and the drawing side by side, saved as `out/side_by_side.png`.
   The terminal prints PASS or FAIL.

**Camera permission (macOS, once):** System Settings > Privacy & Security > Camera: turn on Google Chrome.
Then allow the camera for `localhost` when Chrome asks. The drawing is always of the photo just taken: if the
camera is blocked, the page says how to allow it and waits for you to press Try again. Everything happens in that
one page: the countdown, the live drawing, and your photo beside the finished drawing with PASS or FAIL.

### Without a camera or a browser (for judges and CI)

```bash
./run --no-camera --no-show      # the bundled sample face, nothing opened; prints PASS or FAIL, exit 0 on PASS
./run --photo face.jpg           # any photo
```

Every run writes `out/photo.jpg`, `out/drawing.png`, `out/side_by_side.png`, `out/drawing.mp4` (the run
recorded at real time: the simulator's camera beside the ink, the same view the page shows) and
`out/result.json`.

## PASS and FAIL

The pen tip is measured in the simulation, not assumed. After the arm reaches each pen-down point of the plan
(points every 1.5 mm along every stroke) the demo reads where the pen tip really is. PASS means every one of
those points was within **2.0 mm** of the planned point on the paper and within **1.5 mm** of the paper's
surface, and every stroke was drawn. Anything else is FAIL. `out/result.json` has the worst and mean
deviations.

## The simulation

`portrait_sim/sim.py` builds the cell with MuJoCo's model editor (`MjSpec`):

- The arm is the UFactory Lite6 from MuJoCo Menagerie, the same model the official Viam MuJoCo module
  ([viam-labs/viam-mujoco-sim](https://github.com/viam-labs/viam-mujoco-sim)) bundles. Its joints are
  position servos; the arm moves by physics steps toward servo targets (with gravity compensation, as a real
  arm controller does), never by setting joint angles directly.
- A 100 mm marker on the flange, a 150 x 150 mm sheet of paper 270 mm in front of the arm, and an overview
  camera that renders the recording.
- Inverse kinematics (damped least squares on MuJoCo's Jacobian) keeps the pen pointing straight down. Strokes
  are drawn at 60 mm/s with the pen lifted 12 mm between strokes.
- Ink is laid wherever the measured tip is within 1.5 mm of the paper.

`portrait_sim/portrait.py` turns the photo into strokes: the largest face (OpenCV Haar cascade), edge-preserving
smoothing, Canny edges, thinning, tracing into polylines, and ordering the strokes for the shortest pen-up
travel.

## The Viam module

The cell is also a Viam module, `nsdub:portrait-sim` (`meta.json`), with one model:

| Model | API | What it does |
|---|---|---|
| `nsdub:portrait-sim:artist` | `rdk:service:generic` | `DoCommand {"command": "draw", "photo": "/path/face.jpg"}` draws the photo (no photo: the sample face) in MuJoCo and answers `{"pass", "worst_xy_mm", "worst_z_mm", "points", "strokes", "drawing", "side_by_side"}`. `{"command": "reset"}` sends the arm home. |

Run it under `viam-server` (`brew tap viamrobotics/brews && brew install viam-server`):

```bash
uv run python viam_check.py          # starts viam-server with viam/machine.json, calls draw, prints PASS or FAIL
```

`viam/machine.json` is a local machine config (no Viam account needed) that loads the module from
`module.sh`.

## Tests

```bash
uv run python -m unittest discover -s tests
```

## Test sheet

`TEST_SHEET.md` is a blank sheet for another team to fill in while they try it from this README.

## License

Apache-2.0, see `LICENSE`. Third-party material is listed in `NOTICE`.
