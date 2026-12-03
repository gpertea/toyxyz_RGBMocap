#!/usr/bin/env python3
"""Regression checks for the defects found in an independent review of the scorer (v7 to v8).

Each check reproduces one reviewed defect on controlled CPU arrays (no detector models, no files
outside a temporary folder) and prints PASS when the scorer now behaves correctly, FAIL otherwise.
Exit status = number of failed checks.

  score_figure_match_selftest.py [--scorer PATH/score_figure_match.py]   (default: the copy next to this file)
Running it against a v7 copy of the scorer shows the defects.
"""
import argparse
import importlib.util
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--scorer", default=str(Path(__file__).with_name("score_figure_match.py")))
args = ap.parse_args()
spec = importlib.util.spec_from_file_location("scorer", args.scorer)
s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
print(f"scorer {args.scorer} version {s.VERSION}")

RESULTS = []


def check(name, finding):
    def wrap(fn):
        try:
            ok, detail = fn()
        except Exception as e:                      # an exception is a failed check
            ok, detail = False, f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
            if "--trace" in sys.argv:
                traceback.print_exc()
        RESULTS.append((name, ok))
        print(f"{'PASS' if ok else 'FAIL'}  [{finding}] {name}: {detail}")
        return fn
    return wrap


# ---------------------------------------------------------------- controlled actor (as the reviewer's)
def actor(mask, elbows=((275, 70), (105, 135)), chin_y=62, wrists=((290, 55), (80, 150))):
    lm = np.full((33, 5), np.nan)
    pts = {"sh_l": (230, 90), "sh_r": (130, 90), "hip_l": (220, 170), "hip_r": (140, 170),
           "el_l": elbows[0], "el_r": elbows[1], "wr_l": wrists[0], "wr_r": wrists[1]}
    for k, xy in pts.items():
        lm[s.LM[k]] = [*xy, 0, 1, 1]
    fm = np.tile([180, 50.0, 0], (478, 1))
    fm[33], fm[263], fm[152] = [165, 48, 0], [195, 48, 0], [180, chin_y, 0]
    d = dict(lm=lm, fm=fm, fmat=np.eye(4), dark=np.zeros_like(mask), mask=mask, shape=mask.shape)
    return (d, *s.image_measures(d))


BODY = np.zeros((240, 360), bool); BODY[82:190, 120:241] = True
LOWERED = ((250, 160), (110, 160))           # both elbows well below the shoulder line


def frames_obj(n, fps):
    return SimpleNamespace(files={i: None for i in range(n)}, fps=fps, fps_from="container" if fps else "unknown")


# ---------------------------------------------------------------- 1. frame matching
@check("explicit --frames that a short render cannot meet is an error", 1)
def _():
    try:
        s.plan_frames(frames_obj(342, 24), [("short", frames_obj(18, 24))], "0-341")
    except SystemExit as e:
        return True, str(e).splitlines()[-1].strip()
    return False, "no error"


@check("default run keeps all source frames and reports the short render's missing frames", 1)
def _():
    frames, plans = s.plan_frames(frames_obj(342, 24), [("short", frames_obj(18, 24))])
    c = plans["short"]["coverage"]
    ok = len(frames) == 342 and c["missing_for_scored_frames"] == 324 and c["expected"] == 342 and not c["count_matches"]
    return ok, f"scored {len(frames)}, present {c['present']}/{c['expected']}, missing {c['missing_ranges']}"


@check("different frame rate is refused unless paired by time", 1)
def _():
    try:
        s.plan_frames(frames_obj(342, 24), [("r30", frames_obj(428, 30))])
        return False, "accepted 30 fps against 24 fps"
    except SystemExit:
        pass
    _, plans = s.plan_frames(frames_obj(342, 24), [("r30", frames_obj(428, 30))], pair_by_time=True)
    j = plans["r30"]["map"][341]
    return j == 426, f"source 341 (14.21 s) -> render {j} ({j / 30:.2f} s); {plans['r30']['coverage']['pairing']}"


# ---------------------------------------------------------------- 2. verdicts
IDX = np.arange(342)
KEYS = sum(s.KEYS.values(), [])
GOOD = {k: np.full(342, float(k.startswith("iou"))) for k in KEYS}
FLOORS = {k: 0 for k in KEYS}


@check("3 paired frames of 342 give INCONCLUSIVE, not PASS", 2)
def _():
    sparse = {k: np.where(IDX < 3, v, np.nan) for k, v in GOOD.items()}
    v = s.verdict("sparse", sparse, GOOD, IDX, FLOORS)
    st = [v[b]["status"] for b in s.KEYS]
    return all(x == "INCONCLUSIVE" for x in st), v["line"][:160]


@check("render and reference both at IoU 0.25 (and 28% off elsewhere) cannot PASS", 2)
def _():
    shared = {k: np.full(342, 0.25) for k in KEYS}
    v = s.verdict("shared", shared, shared, IDX, FLOORS)
    rv = s.reference_verdict("ref", shared, IDX)
    st = [v[b]["status"] for b in s.KEYS] + [rv["windows"]["all"][b]["status"] for b in s.KEYS]
    return all(x == "FAIL" for x in st), v["line"][:160]


@check("100 late frames with a 50% larger face fail (window and whole-run line)", 2)
def _():
    minority = dict(GOOD); minority["face_size"] = np.where(IDX >= 242, np.log(1.5), 0)
    thirds = {n: (int(x[0]), int(x[-1])) for n, x in zip(("a", "b", "c"), np.array_split(IDX, 3))}
    v = s.verdict("minority", minority, GOOD, IDX, FLOORS, thirds)
    ok = v["framing"]["status"] == "FAIL" and v["windows"]["c"]["framing"]["status"] == "FAIL" \
        and v["windows"]["a"]["framing"]["status"] == "PASS"
    return ok, v["lines"][0][:140]


@check("bootstrap: no zero-width CI for 5 zeros + 5 ones; gaps are not compacted", 2)
def _():
    short = s.boot_ci(np.r_[np.zeros(5), np.ones(5)])
    one_block = s.boot_ci(np.full(12, 0.09), np.arange(100, 112))
    ## three far-apart blocks: a compacting bootstrap would treat them as one contiguous run
    f = np.r_[np.arange(0, 6), np.arange(150, 156), np.arange(300, 306)]
    x = np.r_[np.zeros(6), np.ones(6), 2 * np.ones(6)]
    ci = s.boot_ci(x, f)
    ok = short is None and one_block is None and ci is not None and ci[1] - ci[0] > 0.5
    return ok, f"10-sample {short}, 12-pair single block {one_block}, 3 separated blocks {ci}"


# ---------------------------------------------------------------- 3. shoulder width and waist sections
@check("one raised elbow invalidates the silhouette shoulder width", 3)
def _():
    arm = BODY.copy(); arm[85:97, 230:301] = True
    m, why, _ = actor(arm)[1:]
    base = actor(BODY, elbows=LOWERED, wrists=((255, 200), (105, 200)))[1:]
    ok = not np.isfinite(m["sil_shoulder_width_over_sw"]) and np.isfinite(base[0]["sil_shoulder_width_over_sw"])
    return ok, f"raised: {why['sil_shoulder_width_over_sw']}; both lowered: {base[0]['sil_shoulder_width_over_sw'] * 100:.0f} px"


@check("shoulder/waist ratio uses the same torso sections on source and render", 3)
def _():
    ws = {f"width_t{t:03d}": v for t, v in zip((40, 50, 60, 70), (0.61, 1.21, 1.21, 1.21))}
    wr = dict(ws, width_t040=np.nan)
    ms = dict(ws, sil_shoulder_width_over_sw=1.21); mr = dict(wr, sil_shoulder_width_over_sw=1.21)
    rs = {k: "ok" for k in ms}; rr = {k: "ok" for k in mr}
    s.common_waist(ms, mr, rs, rr)
    a, b = ms["sil_sw_over_waist_sil"], mr["sil_sw_over_waist_sil"]
    return abs(a - b) < 1e-9, f"source {a:.3f} vs render {b:.3f} (was 1.98 vs 1.00)"


# ---------------------------------------------------------------- 4. neck sign and stable normal
@check("chin below the shoulder line gives a negative neck height; normal not flipped", 4)
def _():
    above = actor(BODY, elbows=LOWERED)
    below = actor(BODY, elbows=LOWERED, chin_y=118)
    a, b = above[1]["neck_chin_over_face"], below[1]["neck_chin_over_face"]
    same_up = np.allclose(above[3]["up"], below[3]["up"])
    return a > 0 > b and same_up, f"above {a:+.3f}, below {b:+.3f} face; up {below[3]['up']}"


# ---------------------------------------------------------------- 5. foreground and actor
def flat_scene():
    gray = np.full((280, 380, 3), 80, np.uint8)
    truth = np.zeros(gray.shape[:2], bool); truth[35:235, 140:260] = True
    gray[truth] = 200
    return gray, truth


@check("a flat border does not bypass the segmenter (default policy)", 5)
def _():
    gray, truth = flat_scene()
    nonbg, bright, frac = s.border_diff(gray)
    inst = truth.copy(); inst[:40] = False                     # segmenter instance (deliberately different)
    d = dict(shape=truth.shape, inst=inst[None], conf=np.array([0.9]), mpseg=inst, nonbg=nonbg, bright=bright,
             flat_frac=frac, n_pose=1)
    m, how = s.foreground(d, s.default_policy(None))
    return how == "segmenter" and np.array_equal(m, inst) and frac > 0.5, f"policy {s.default_policy(None)}, method {how}"


@check("flat policy keeps a dark connected sleeve and real enclosed background", 5)
def _():
    gray, truth = flat_scene()
    sleeve = np.zeros_like(truth); sleeve[80:125, 80:140] = True
    gray[sleeve] = 24
    hole = np.zeros_like(truth); hole[70:190, 160:240] = True
    gray[hole] = 80
    person = (truth | sleeve) & ~hole
    _, m = s.flat_mask(gray, guide=person)
    kept, filled = int((m & sleeve).sum()), int((m & hole).sum())
    return kept == sleeve.sum() and filled == 0, f"sleeve {kept}/{sleeve.sum()} kept, enclosed background {filled}/{hole.sum()} filled"


@check("flat policy drops a second actor not in the selected person", 5)
def _():
    gray, truth = flat_scene()
    other = np.zeros_like(truth); other[55:205, 270:330] = True
    gray[other] = 200
    _, m = s.flat_mask(gray, guide=truth)
    return int((m & other).sum()) == 0, f"second actor pixels kept {int((m & other).sum())}/{other.sum()}"


@check("two people in a frame: frame refused with reason", 5)
def _():
    a, b = np.zeros((240, 360), bool), np.zeros((240, 360), bool)
    a[20:200, 40:120] = True; b[30:210, 200:300] = True
    d = dict(inst=np.stack([a, b]), conf=np.array([0.9, 0.8]), n_pose=1)
    n = s.people(d)
    S, R = actor(BODY, elbows=LOWERED), actor(BODY, elbows=LOWERED)
    R[0]["people"] = n
    rows = s.compare(S, R, 240)[0]
    bad = all(not np.isfinite(r[4]) and "multiple_people" in r[5] for r in rows)
    return n == 2 and bad, f"people {n}; all {len(rows)} rows invalid: {bad}"


@check("actor mask chosen by IoU with the pose segmentation, not raw overlap", 5)
def _():
    pose = np.zeros((240, 360), bool); pose[50:150, 100:150] = True
    big = np.zeros_like(pose); big[0:240, 60:360] = True
    exact = pose.copy(); exact[50:52] = False
    d = dict(shape=pose.shape, inst=np.stack([big, exact]), conf=np.array([0.9, 0.9]), mpseg=pose)
    m, how = s.foreground(d, "segmenter")
    return np.array_equal(m, exact), f"picked {'matching' if np.array_equal(m, exact) else 'large'} instance ({how})"


# ---------------------------------------------------------------- 6. torso IoU region and arm crossing
@check("foreground outside the torso quad does not change the torso IoU", 6)
def _():
    out = BODY.copy(); out[105:150, 20:60] = True
    hang = dict(elbows=((285, 150), (75, 150)), wrists=((290, 200), (70, 200)))   # arms clear of the torso region
    rows = s.compare(actor(BODY, **hang), actor(out, **hang), 240)[0]
    t = next(r for r in rows if r[1] == "iou_aligned_torso")
    return abs(t[4] - 1) < 1e-9, f"torso IoU {t[4]} ({t[5]}), was 0.843"


@check("forearm crossing the torso with both ends outside is flagged", 6)
def _():
    g = actor(BODY, elbows=((300, 130), (80, 160)), wrists=((70, 130), (80, 200)))[3]
    return g["arm_over_torso"] is True, f"flag {g['arm_over_torso']}"


# ---------------------------------------------------------------- 7. detector details
@check("face fallback without pose maps y by image height (portrait)", 7)
def _():
    det = s.Detector.__new__(s.Detector)
    det.mp = SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=0))
    det.yolo = None
    det.pose = SimpleNamespace(detect=lambda image: SimpleNamespace(pose_landmarks=[]))
    marks = [SimpleNamespace(x=.5, y=.4, z=0)] * 478
    det.face = SimpleNamespace(detect=lambda image: SimpleNamespace(face_landmarks=[marks],
                                                                    facial_transformation_matrixes=[np.eye(4)]))
    fm = det(np.zeros((1280, 720, 3), np.uint8))["fm"]
    return abs(fm[33, 1] - 512) < 1e-6 and abs(fm[33, 0] - 360) < 1e-6, f"y {fm[33, 1]:.0f} px (want 512), x {fm[33, 0]:.0f}"


@check("cache key includes the detector configuration", 7)
def _():
    tmp = Path(tempfile.mkdtemp(prefix="selftest-cache-", dir=Path(__file__).parent))
    (tmp / "in").mkdir(); cv2.imwrite(str(tmp / "in" / "f0001.png"), np.zeros((20, 20, 3), np.uint8))

    class Mock:
        def __init__(self, v):
            self.v, self.config_id = v, f"mock-{v}"

        def __call__(self, img, alpha=None):
            h, w = img.shape[:2]; z = np.zeros((h, w), bool)
            return dict(lm=np.full((33, 5), np.nan), fm=np.full((478, 3), np.nan), fmat=np.eye(4), mpseg=z,
                        inst=np.full((1, h, w), self.v), conf=np.array([0.9]), n_pose=0, face_src="none",
                        nonbg=z, bright=z, flat_frac=0.0, dark_raw=z, alpha=None, pixhash="x")
    try:
        fr = s.Frames(tmp / "in", 1)
        a = s.detect_cached(fr, 0, Mock(False), tmp)["inst"].any()
        b = s.detect_cached(fr, 0, Mock(True), tmp)["inst"].any()
        a2 = s.detect_cached(fr, 0, Mock(False), tmp)["inst"].any()        # from cache
        lam = lambda px: dict(segsrc="mock-True")                           # no config_id: never cached
        c = s.detect_cached(fr, 0, lam, tmp).get("segsrc")
    finally:
        shutil.rmtree(tmp)
    return (not a) and b and (not a2) and c == "mock-True", f"first {a}, second detector {b}, first again {a2}, uncached mock {c}"


@check("unknown frontal level is an explicit invalid reason", 7)
def _():
    r = s.turned({"sw_over_face": 1.5}, None)
    return r == "frontal_level_unknown", f"turned(..., None) -> {r}"


@check("mixed resolution is rejected with a clear error", 7)
def _():
    try:
        s.compare(actor(BODY), actor(BODY[::2, ::2]), 240)
        return False, "accepted"
    except ValueError as e:
        return "image size differs" in str(e), str(e)


fails = sum(not ok for _, ok in RESULTS)
print(f"{len(RESULTS) - fails}/{len(RESULTS)} checks pass")
sys.exit(fails)
