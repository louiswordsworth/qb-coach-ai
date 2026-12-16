# QB Throwing Coach

A computer-vision tool that analyses quarterback throwing mechanics from ordinary phone video. It uses MediaPipe pose estimation to track the thrower's joints, finds the key moments of the throw, and gives coaching feedback, including whether the hand is in a **C or U shape** at the loaded position.

> **Status:** works end to end on real training footage: 28 handheld, floodlit clips of one QB filmed from in front, behind and at angles, with other players in shot. Release is found in **21/21 throws**, median error **0.04 s**, 90% within 3 frames ([evaluation](dataset/evaluation.md)). Coaching thresholds are placeholders until the coach labels the clips.

<p align="center"><img src="media/demo.gif" width="420" alt="Skeleton overlay on a real throw, labelled LOADED: C SHAPE"></p>

▶️ [Watch the 44-second demo video](media/qb_coach_linkedin.mp4)

## What it checks

| Check | When | How |
|---|---|---|
| **C vs U release shape** | Loaded position | Wrist bend (forearm vs hand) **and** palm tilt (palm vs flat) in 3D. Both must agree, otherwise "unclear". |
| **Both feet down** | Foot plant and release | 3D height of each foot's lowest point, relative to the pre-throw stance. Catches throws made off one leg and fading away. |
| Stride length | Foot plant | 3D ankle-to-ankle distance ÷ leg length |
| Hip–shoulder separation | Foot plant | Rotation of hip line vs shoulder line, seen from above |
| Elbow height | Foot plant | Throwing elbow vs shoulder, in torso lengths |
| Release height | Top of the arm | Reported, not judged until calibrated |
| Arm slot gate | Top of the arm | Overhead and sidearm throws are recognised and the arm checks are skipped, because the rules are built for a 3/4 slot |

Why C vs U matters: a U shape tips the nose of the ball up, so wind pushes it off line. A C keeps it neutral. Tom Brady explained this on the Fox broadcast of the January 2026 49ers–Eagles wild-card game.

## Built for real footage

Tested on the team's own clips, which broke every assumption of a "clean" setup. Each problem found there has a fix and a test:

| Problem in the real footage | What the tool does |
|---|---|
| Filmed from in front, behind and at angles, not side-on | Measures from MediaPipe's 3D body landmarks (hip-centred metres), so speeds and angles don't depend on where the camera is. Throw direction = where the chest faces just after release, which also reports the camera view. |
| Other players in shot, including another QB throwing alongside | Detects up to 4 people per frame and follows the target (e.g. darkest clothing) with a Viterbi path that penalises jumps. If the target leaves shot, the track drops out instead of switching to someone else. |
| Phone panning, zooming and shaking | Measures the camera's movement from the background and undoes it before any image-based measurement. |
| Clip filmed upside down | `--rotation auto` tests each orientation and uses the one where people stand upright. |
| Tracking glitches in crowds made fake "throws" | Release must be a believable peak: no skeleton-wide jump, wrist clearly visible, hand above the shoulder. |
| MediaPipe's 3D foot depth is noisy | Foot plant uses the 2D image for side-on/angled views and smoothed 3D for front/behind; if it never settles, plant-based checks say "not assessed" instead of guessing. |

## How it works

```
video → pose (MediaPipe, several people) → pick the thrower → undo camera motion → clean → phases → measurements → rules → feedback + overlay
```

1. **Pose** (`pose.py`, `people.py`): 33 landmarks per person per frame, in pixels and 3D metres; the target is followed through the clip.
2. **Camera** (`camera.py`): background tracked frame to frame (thrower masked out), shift + zoom + rotation fitted with RANSAC, chained back to the first frame.
3. **Clean** (`signals.py`): short gaps filled by interpolation; jitter removed with a Savitzky–Golay filter, which keeps peaks better than a moving average.
4. **Phases** (`phases.py`):
   - release = peak 3D throwing-wrist speed relative to the hips, refined to sub-frame time (at 30 fps release often falls between frames)
   - loaded position = hand furthest back along the throw direction before release, where C/U is judged
   - foot plant = stride stops, no later than just after the loaded position
   - top of the arm = hand highest around release, where arm slot is measured
5. **Measurements** (`metrics.py`) and **rules** (`rules.py`): explainable thresholds, so feedback says *why*. If landmarks aren't visible enough, it says "couldn't assess".
6. **Footage checks** (`footage.py`): if the thrower was lost for most of the clip, or the camera moved in a way that couldn't be followed, all feedback is held back.

### Design decisions

- **Rules over a trained model**: a few hundred labelled throws is too little to train on raw video, but plenty to set thresholds on a few measurements. `calibrate` compares the rules against logistic regression and a decision tree anyway.
- **Split by player, not by throw**: thresholds are learned on some players and tested on players never seen.
- **Say "not assessed" rather than guess**: front-on clips hide the hand behind the ball, so C/U isn't called there; noisy foot tracking means no foot plant, not a made-up one.

## Setup

```bash
pip install -r requirements.txt
python -m qbcoach download-model
```

## Usage

```bash
# One throw: prints feedback, writes JSON + overlay video
python -m qbcoach analyze throw.mov --out results/

# Real-world clip: other people in shot, maybe filmed upside down
python -m qbcoach analyze throw.mov --num-poses 4 --target darkest --rotation auto --arm right

# Whole dataset: one feature row per clip in the log (landmarks are cached, so reruns are fast)
python -m qbcoach batch dataset/clip_log.csv --videos footage/ --out features.csv --num-poses 4 --rotation auto

# Learn C/U thresholds on some players, test on held-out ones (needs coach_label filled in)
python -m qbcoach calibrate features.csv --test-players P07,P08 --out calibration/

# Use the calibrated thresholds
python -m qbcoach analyze throw.mov --config calibration/config_calibrated.json

# Demo app
streamlit run app.py
```

## Dataset

`dataset/` holds the results for the team's first 28 clips:
- `clip_log.csv`: one row per clip, with which clips contain a pass by the QB in black, the release time judged by eye, and empty `coach_label` / `intended_shape` columns for the coach
- `features.csv`: every measurement per clip, plus the release-time error against the answer key
- `evaluation.md`: accuracy and what's still needed

`media/` holds the demo GIF, the LinkedIn demo video and its post text.

## Project layout

```
qbcoach/
  pose.py        MediaPipe wrapper, multi-person detection, rotation → PoseSequence (cacheable)
  people.py      clothing darkness + Viterbi tracking of the target person
  camera.py      measures and undoes camera pans, zooms and shake
  signals.py     gap filling and smoothing
  phases.py      release, throw direction/view, loaded position, foot plant, top of the arm
  metrics.py     measurements, each with visibility checks
  rules.py       arm-slot gate, C/U rule, feedback text
  footage.py     checks a clip can be trusted before coaching
  pipeline.py    ties it together
  overlay.py     skeleton overlay video with slow motion and summary card
  calibrate.py   threshold learning and held-out evaluation
  storage.py     SQLite progress tracking
  cli.py         commands
app.py           Streamlit demo
dataset/         clip log, features and evaluation for the team footage
tests/           50 tests on synthetic throws with known answers
media/           demo GIF, demo video, LinkedIn post
```

## Tests

```bash
python -m pytest
```

50 tests. Synthetic throws are built in 3D and "filmed" from side-on, angled, in front and behind, and must give the same phases, C/U label and feedback from every angle. Also covered: left-handers and auto arm detection, one-leg and fade-away throws, tracking glitches and dropouts, low-hand arm swings not counted as throws, person selection, moving cameras (pan, zoom, shake), footage checks, calibration and storage.

## Limitations

- C/U has only been seen on C throws so far; the split can't be validated until some U throws are filmed and labelled.
- MediaPipe's 3D depth is its noisiest axis, so hip–shoulder separation, stride and feet height are approximate, and foot plant isn't always found.
- The one false detection so far: an arm swung over the head while walking (IMG_1176).
- Camera compensation assumes the phone stays in roughly one spot; walking alongside the thrower isn't fully corrected.
- Raw footage isn't in this repo because it shows identifiable people.
