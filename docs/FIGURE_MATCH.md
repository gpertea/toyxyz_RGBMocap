# Figure-match scorer

`tools/score_figure_match.py` scores how well a rendered figure matches the person in the
source video, from pixels only. Use it to check a capture, a retarget or a render setup
without judging frames by eye: is the figure framed like the performer, are the head, neck
and shoulder proportions the same, does the silhouette overlap.

It runs the same detectors on each source frame and on the matching render frame and compares
their outputs, so detector bias largely cancels:

- MediaPipe Pose for shoulders, elbows, wrists, hips and head points.
- MediaPipe Face Landmarker on a 512 px head crop for face size, chin and head pitch.
- A person segmenter (YOLOv8s-seg) for the silhouette.

## What it reports

| Group | Measures |
|---|---|
| Framing | face size, head x and y, shoulder-line height, torso centre (two-sided, in px and fraction of height) |
| Proportions | chin to shoulder line in face sizes (signed), silhouette shoulder width over face size, left and right shoulder slope, shoulder over waist and hip width |
| Shape | silhouette IoU raw, after a torso similarity, and inside the torso quad |

Each measure gets PASS, FAIL or INCONCLUSIVE for the whole run and for each `--window`:

- against the first render (the reference, or `--reference LABEL`): not worse than it beyond
  its own noise floor, by a moving-block bootstrap over time;
- against absolute limits on the median error versus the source.

INCONCLUSIVE means too little paired data: fewer than 12 paired frames, fewer than 3 occupied
12-frame time blocks, or no noise floor. A frame with more than one detected person is refused.
Missing render frames are reported, never silently dropped.

## Requirements

Any Python 3.10+ environment with `numpy`, `opencv-python`, `mediapipe` and `ultralytics`.
The app runtimes do not ship MediaPipe; use a separate environment. CPU is enough.

Put the three model files in `models/figure_match/` in this checkout, in `~/.cache/figure-match/`,
or in the folder named by `FIGURE_MATCH_MODELS`; or pass `--pose-model`, `--face-model` and
`--seg-model`:

| File | Source |
|---|---|
| `pose_landmarker_full.task` | MediaPipe Pose Landmarker (full) model |
| `face_landmarker.task` | MediaPipe Face Landmarker model |
| `person_yolov8s-seg.pt` | a YOLOv8s-seg person model, for example the one in `Bingsu/adetailer` on Hugging Face |

Without the segmenter file the pose and face measures still run; silhouette measures need it.

## Use

```bash
# source video against two render folders (files fNNNN.png, f0001 = first source frame)
python tools/score_figure_match.py source.mp4 reference=renders/ref candidate=renders/new \
    --out score-out --window early=0-119 --window late=288-341

# flat-background clay renders: threshold the border colour inside the segmenter's person
python tools/score_figure_match.py source.mp4 ref=renders/ref new=renders/new \
    --foreground renders=flat --out score-out

# a few frames only; take levels and noise floors from an earlier full run
python tools/score_figure_match.py source.mp4 ref=renders/ref new=renders/new \
    --frames 0,60,131 --noise-floor full-run/summary.json --out quick-out
```

Renders may be videos or folders. Videos carry their frame rate; folders take `--fps LABEL=R`
or are assumed to run at the source rate. Different rates are refused unless `--pair-by-time`.
Different image sizes are an error.

Outputs in `--out`: `verdicts.txt`, `summary.json`, `per_frame.tsv` (every value with a reason,
"ok" or why it is invalid), `frame_info.tsv`, an annotated `sheet.jpg`, and a detection cache
keyed by the model bytes and detector options.

## Checks

`python tools/score_figure_match_selftest.py` runs 21 regression checks on synthetic arrays
(no model files needed). `--make-test-copy SOURCE DIR --scale 0.9 --shift 30,-40` writes a
scaled and shifted copy of the source to confirm that a known framing error is measured.

## Limits

- One person per frame; no actor association.
- Shoulder width from pose landmarks does not follow the true joint span on untextured
  figures, so shoulder width is taken from the silhouette and needs both elbows clear of the
  shoulder line; otherwise that frame is invalid for the measure.
- Legs and feet are not scored.
- Loose clothing widens the source silhouette; read shape verdicts against the reference
  render rather than as an absolute match.
