#!/usr/bin/env python3
"""Score how well rendered figures match the person in a source video, from pixels only.

The same detectors run on the source frame and on each render frame and their outputs are
compared, so detector definition bias cancels: MediaPipe Pose (body landmarks), MediaPipe Face
Landmarker (face size, chin, head pitch), and a person segmenter (YOLOv8s-seg). Three questions:
  framing      where the figure sits and how large it is (two-sided; px and fraction of H)
  proportions  scale-free ratios and shoulder slope, source vs render, gated per frame
  shape        silhouette IoU after a torso similarity, whole figure and inside the torso quad
Foreground (--foreground, per input): segmenter (default for photos and opaque renders), alpha
(renderer alpha, used automatically when the alpha channel varies), or flat (border-colour
threshold restricted to the segmenter's person and its dark pixels; only on explicit request).
Frames with more than one detected person are refused (no actor association is attempted).
Every per-frame value carries a reason ("ok" or why it is invalid). Verdicts per render and per
window: PASS, FAIL or INCONCLUSIVE, against the reference render and against absolute limits
vs the source, with a time-block bootstrap; PASS needs paired coverage in several time blocks.

Frame pairing: video frame k = index k; folder file fNNNN.png = index NNNN-1 (--folder-base).
Every source frame is scored; a render frame that is absent is reported as missing (never
silently dropped). Rates: videos carry theirs, folders take --fps LABEL=R (else assumed equal to
the source, reported). Different rates are refused unless --pair-by-time (nearest frame in time).
Usage:
  score_figure_match.py SOURCE [LABEL=]RENDER ... --out DIR [--frames 0-341|0,131,...]
      [--window NAME=A-B ...] [--reference LABEL] [--noise-floor FULL_RUN/summary.json]
      [--foreground renders=flat] [--gt LABEL=bone_pixels.json]
  score_figure_match.py --make-test-copy SOURCE DIR --scale 0.9 --shift 30,-40
  score_figure_match.py --detect-only INPUT --cache DIR      (fill the detection cache)
"""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

VERSION = 8
DETECT_VERSION = 8              # detector output layout; part of the cache key
## detector models: FIGURE_MATCH_MODELS, else models/figure_match beside tools/, else ~/.cache/figure-match
## (see docs/FIGURE_MATCH.md)
_LOCAL = Path(__file__).resolve().parent.parent / "models" / "figure_match"
MODELS = Path(os.environ.get("FIGURE_MATCH_MODELS") or (_LOCAL if _LOCAL.is_dir() else Path.home() / ".cache" / "figure-match"))
POSE_MODEL = str(MODELS / "pose_landmarker_full.task")
FACE_MODEL = str(MODELS / "face_landmarker.task")
SEG_MODEL = str(MODELS / "person_yolov8s-seg.pt")
VIS = 0.6                       # landmark visibility and presence threshold
FLAT_TOL = 10                   # channel distance from the border colour that still counts as background
DARK = 60                       # gray level below which a masked pixel counts as hair (clay is >= 72)
PERSON_CONF, PERSON_AREA = 0.5, 0.15   # a second person: segmenter conf >= 0.5 and area >= 15% of the largest
LM = dict(nose=0, eye_l=2, eye_r=5, ear_l=7, ear_r=8, sh_l=11, sh_r=12, el_l=13, el_r=14,
          wr_l=15, wr_r=16, pk_l=17, pk_r=18, ix_l=19, ix_r=20, hip_l=23, hip_r=24)
HAND = list(range(15, 23))
FM_EYE, FM_CHIN = (33, 263), 152          # face mesh outer eye corners, chin
PROFILE_T = np.round(np.arange(0.1, 1.05, 0.1), 2)
WAIST_T = (0.4, 0.5, 0.6, 0.7)
TORSO_MARGIN = 0.3              # lateral widening of the shoulder-hip joint quad for the torso IoU region
SLOPE_F = np.round(np.arange(0.6, 1.05, 0.1), 2)   # lateral fractions of the half shoulder width
GT_BONES = dict(sh_l=75, sh_r=39, el_l=76, el_r=40, wr_l=77, wr_r=41, hip_l=2, hip_r=18)
GT_HEAD, GT_NECK = 113, 110


# ---------------------------------------------------------------- input frames
class Frames:
    """A video or a folder of fNNNN.png, addressed by 0-based index; fps None for folders unless given."""

    def __init__(self, path, base, fps=None):
        self.path = Path(path)
        self.fps, self.fps_from = (float(fps), "given") if fps else (None, "unknown")
        if self.path.is_dir():
            self.files = {int(m.group(1)) - base: p for p in self.path.iterdir()
                          if (m := re.fullmatch(r"f(\d+)\.png", p.name))}
        else:
            cap = cv2.VideoCapture(str(self.path))
            if not cap.isOpened():
                raise SystemExit(f"cannot open {path}")
            self.files = {i: None for i in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))}
            if not fps and cap.get(cv2.CAP_PROP_FPS) > 0:
                self.fps, self.fps_from = float(cap.get(cv2.CAP_PROP_FPS)), "container"
            cap.release()
        self.cache = {}

    def stamp(self, i):
        """Input identity: resolved path, size, nanosecond mtime, index."""
        p = self.files[i] or self.path
        st = p.stat()
        return f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}|{i}"

    def load(self, needed):
        """Decode the needed video frames in one pass (folders read lazily)."""
        if self.path.is_dir() or not needed:
            return
        cap = cv2.VideoCapture(str(self.path)); i = 0
        while i <= max(needed):
            ok, f = cap.read()
            if not ok:
                break
            if i in needed:
                self.cache[i] = f
            i += 1
        cap.release()

    def get(self, i, alpha=False):
        """BGR image (and the alpha channel or None when alpha=True)."""
        if self.path.is_dir():
            img = cv2.imread(str(self.files[i]), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise SystemExit(f"cannot read {self.files[i]}")
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            a = img[..., 3] if img.shape[2] == 4 else None
            img = np.ascontiguousarray(img[..., :3])
            if img.dtype != np.uint8:
                img = (img / 257).astype(np.uint8); a = None if a is None else (a / 257).astype(np.uint8)
            return (img, a) if alpha else img
        if i not in self.cache:
            self.load({i})
        img = self.cache.pop(i)
        return (img, None) if alpha else img


def plan_frames(source, renders, spec=None, pair_by_time=False):
    """Pair source indices with each render's indices.

    Returns (frames, plans): frames = scored source indices (all source frames, or the explicit
    request, which must be fully available in the source and in every render or SystemExit);
    plans[label] = dict(map={source index: render index}, coverage report)."""
    src = sorted(source.files)
    if spec:
        want = parse_frames(spec, None)
        miss = [i for i in want if i not in source.files]
        if miss:
            raise SystemExit(f"--frames: {len(miss)} requested frames are not in the source "
                             f"(source has {len(src)}: {span_text(src)}); missing {span_text(miss)}")
        frames = want
    else:
        frames = src
    plans, errors = {}, []
    fs = source.fps
    for label, fr in renders:
        rr = fr.fps if fr.fps else fs
        rate = ("container" if fr.fps_from == "container" else "given") if fr.fps else "assumed equal to source"
        if fs and rr and abs(rr - fs) > 1e-3 * fs:
            if not pair_by_time:
                raise SystemExit(f"{label}: frame rate {rr:g} differs from the source {fs:g}; refusing "
                                 "(re-render at the source rate, or pass --pair-by-time)")
            m = {i: int(round(i * rr / fs)) for i in frames}
            expected = int(round(len(src) * rr / fs))
            offs = [abs(m[i] / rr - i / fs) for i in frames]
            pairing = f"by time (nearest frame, max offset {1000 * max(offs):.1f} ms)"
        else:
            m = {i: i for i in frames}; expected = len(src)
            pairing = "by index (equal rates)" if fr.fps and fs else "by index (rate " + rate + ")"
        mapped = sorted(set(m.values()))
        missing = [i for i in frames if m[i] not in fr.files]
        dup = len(frames) - len(mapped)
        extra = sorted(j for j in fr.files if j >= expected or j < 0)
        cov = {"present": len(fr.files), "expected": expected, "rate_fps": rr, "rate_from": rate,
               "source_fps": fs, "pairing": pairing, "scored_source_frames": len(frames),
               "missing_for_scored_frames": len(missing), "missing_ranges": span_text(missing),
               "repeated_render_frames_from_pairing": dup, "extra_render_frames": span_text(extra),
               "count_matches": len(fr.files) == expected}
        if spec and missing:
            errors.append(f"{label}: {len(missing)} requested frames have no render frame ({span_text(missing)}; "
                          f"render has {len(fr.files)} of {expected} expected)")
        plans[label] = dict(map=m, coverage=cov)
    if errors:
        raise SystemExit("--frames cannot be met:\n  " + "\n  ".join(errors))
    return frames, plans


def span_text(idx):
    """Compact range text, e.g. '0-17,40,42-45'."""
    idx = sorted(idx); out = []; k = 0
    while k < len(idx):
        j = k
        while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1:
            j += 1
        out.append(f"{idx[k]}" if j == k else f"{idx[k]}-{idx[j]}"); k = j + 1
    return ",".join(out)


# ---------------------------------------------------------------- detection
def file_digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


class Detector:
    """Raw detector outputs; the foreground policy is applied later (see foreground())."""

    def __init__(self, pose_model, face_model, seg_model):
        missing = [p for p in (pose_model, face_model) if not Path(p).is_file()]
        if missing:
            sys.exit("Missing detector model(s): %s\nSee docs/FIGURE_MATCH.md, or pass --pose-model / --face-model / "
                     "--seg-model, or set FIGURE_MATCH_MODELS." % ", ".join(map(str, missing)))
        import mediapipe as mp
        v = mp.tasks.vision
        base = lambda p: mp.tasks.BaseOptions(model_asset_path=p)
        self.mp = mp
        self.pose = v.PoseLandmarker.create_from_options(v.PoseLandmarkerOptions(
            base_options=base(pose_model), running_mode=v.RunningMode.IMAGE, output_segmentation_masks=True,
            num_poses=2))
        self.face = v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(
            base_options=base(face_model), running_mode=v.RunningMode.IMAGE,
            output_facial_transformation_matrixes=True))
        self.yolo = None
        if seg_model and Path(seg_model).exists():
            from ultralytics import YOLO
            self.yolo = YOLO(seg_model)
        opts = dict(pose_num_poses=2, pose_seg=True, face_crop=512, yolo_imgsz=640, yolo_device="cpu",
                    person_conf=PERSON_CONF, person_area=PERSON_AREA, flat_tol=FLAT_TOL, dark=DARK,
                    detect_version=DETECT_VERSION)
        ## the cache key follows the model bytes, not where the files are kept
        name = lambda p: Path(p).name
        self.config = dict(pose=[name(pose_model), file_digest(pose_model)], face=[name(face_model), file_digest(face_model)],
                           seg=[name(seg_model), file_digest(seg_model)] if self.yolo else None, options=opts)
        self.config_id = hashlib.sha1(json.dumps(self.config, sort_keys=True).encode()).hexdigest()[:16]

    def __call__(self, bgr, alpha=None):
        h, w = bgr.shape[:2]
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        res = self.pose.detect(img)
        lm = np.full((33, 5), np.nan); mpseg = np.zeros((h, w), bool)
        n_pose = len(res.pose_landmarks) if res.pose_landmarks else 0
        if n_pose:
            lm = np.array([[p.x * w, p.y * h, p.z * w, p.visibility, p.presence] for p in res.pose_landmarks[0]])
            mpseg = np.asarray(res.segmentation_masks[0].numpy_view())[..., 0] > 0.5
        ## face landmarker on a 512 px head crop centred on the pose head points (the full-frame face
        ## detector misses small clay faces); the same crop rule runs on source and render.
        ## Without pose head points: the full frame (x scaled by w, y by h, z by w)
        x0, y0, sx, sy, fimg, fsrc = 0.0, 0.0, float(w), float(h), img, "full_frame"
        head = lm[[0, 2, 5, 7, 8], :2]
        if np.isfinite(head).all():
            c = head.mean(axis=0); span = max(np.ptp(head[:, 0]), np.ptp(head[:, 1]), 20.0)
            half = int(max(2.2 * span, 80)); x0, y0 = int(c[0]) - half, int(c[1]) - half; sx = sy = 2.0 * half
            pt, pb, pl, pr = max(-y0, 0), max(y0 + 2 * half - h, 0), max(-x0, 0), max(x0 + 2 * half - w, 0)
            crop = np.pad(bgr, ((pt, pb), (pl, pr), (0, 0)), mode="edge")[y0 + pt:y0 + pt + 2 * half,
                                                                           x0 + pl:x0 + pl + 2 * half]
            crop = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA if sx > 512 else cv2.INTER_CUBIC)
            fimg = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            fsrc = "head_crop"
        fres = self.face.detect(fimg)
        fm, fmat = np.full((478, 3), np.nan), np.full((4, 4), np.nan)
        if fres.face_landmarks:
            fm = np.array([[x0 + p.x * sx, y0 + p.y * sy, p.z * sx] for p in fres.face_landmarks[0]])
            fmat = np.array(fres.facial_transformation_matrixes[0])
        else:
            fsrc = "none"
        ## person instances; the actor is the instance best matching the pose segmentation (IoU)
        inst, conf = np.zeros((0, h, w), bool), np.zeros(0)
        if self.yolo is not None:
            ## imgsz 640 (default); at 1024 this model cut the head off the source person
            r = self.yolo.predict(bgr, device="cpu", retina_masks=True, verbose=False)[0]
            if r.masks is not None and len(r.masks.data):
                inst = r.masks.data.cpu().numpy() > 0.5
                conf = r.boxes.conf.cpu().numpy().astype(float)
        nonbg, bright, flat_frac = border_diff(bgr)
        return dict(lm=lm, fm=fm, fmat=fmat, mpseg=mpseg, inst=inst, conf=conf, n_pose=n_pose, face_src=fsrc,
                    nonbg=nonbg, bright=bright, flat_frac=flat_frac,
                    dark_raw=cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) < DARK,
                    alpha=None if alpha is None or alpha.min() == alpha.max() else alpha > 127,
                    pixhash=hashlib.md5(np.ascontiguousarray(bgr).tobytes()).hexdigest()[:16])


def border_diff(bgr, tol=FLAT_TOL):
    """Pixels unlike the border colour, pixels brighter than it, and the fraction of flat border."""
    border = np.concatenate([bgr[:6].reshape(-1, 3), bgr[-6:].reshape(-1, 3),
                             bgr[:, :6].reshape(-1, 3), bgr[:, -6:].reshape(-1, 3)]).astype(int)
    bg = np.median(border, axis=0)
    ## measured: clay renders >= 0.70 of the border within tol, the source photo <= 0.24
    frac = float(np.mean(np.abs(border - bg).max(axis=1) <= tol))
    diff = bgr.astype(int) - bg
    return np.abs(diff).max(axis=2) > tol, diff.mean(axis=2) > 0, frac


def flat_mask(bgr, tol=FLAT_TOL, guide=None):
    """Border-colour foreground: (border is flat, mask). Without a guide every non-background pixel
    is kept (several actors stay merged). With guide (the selected person's segmenter mask) only
    connected parts touching the guide are kept, and darker-than-backdrop pixels (cast shadows)
    only inside the guide. Enclosed holes are filled only where the pixel differs from the backdrop,
    so real negative space between arm and torso stays background."""
    nonbg, bright, frac = border_diff(bgr, tol)
    return frac > 0.5, flat_refine(nonbg, bright, guide)


def flat_refine(nonbg, bright, guide=None):
    m = nonbg.copy()
    if guide is not None:
        ## darker-than-backdrop pixels count only inside the segmenter's person (a dark sleeve, clay in
        ## shadow); outside it they are the cast shadow on the backdrop
        m &= bright | guide
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 400
    if guide is not None:                     # only the selected person's connected parts
        touch = np.zeros(n, bool); touch[np.unique(lab[guide & (lab > 0)])] = True
        keep &= touch
    m = keep[lab].astype(np.uint8)
    ff = np.pad(m, 1).copy(); cv2.floodFill(ff, None, (0, 0), 1)
    holes = (1 - ff[1:-1, 1:-1]).astype(bool)
    return m.astype(bool) | (holes & nonbg)


def people(d):
    """Detected people: max of pose detections and confident, large segmenter instances."""
    conf, inst = d.get("conf", np.zeros(0)), d.get("inst", np.zeros((0, 1, 1), bool))
    n_seg = 0
    if len(conf):
        area = inst.reshape(len(inst), -1).sum(1); big = (conf >= PERSON_CONF)
        n_seg = int((big & (area >= PERSON_AREA * area[big].max())).sum()) if big.any() else 0
    return max(int(d.get("n_pose", 1)), n_seg)


def foreground(d, policy):
    """Apply a foreground policy to raw detections: returns (mask, method)."""
    inst, mpseg = d["inst"], d["mpseg"]
    seg, how = np.zeros(d["shape"], bool), "no_person"
    if len(inst):
        if mpseg.any():
            ious = [iou(c, mpseg) for c in inst]
            k = int(np.argmax(ious))
            if ious[k] > 0.3:
                seg, how = inst[k], "segmenter"
            else:
                how = "segmenter_no_match_to_pose"
        elif len(inst) == 1:
            seg, how = inst[0], "segmenter_without_pose"
        else:
            how = "segmenter_several_without_pose"
    elif mpseg.any():
        seg, how = mpseg, "pose_segmentation"
    if policy == "alpha":
        if d.get("alpha") is None:
            raise SystemExit("--foreground alpha: input has no varying alpha channel")
        return d["alpha"], "alpha"
    if policy == "flat":
        if d["flat_frac"] <= 0.5:
            return seg, how + "(flat_unavailable)"
        if not seg.any():
            return seg, "flat_without_person"
        return flat_refine(d["nonbg"], d["bright"], seg), "flat_guided"
    return seg, how


def cache_path(frames, idx, det, cache_dir):
    stamp = f"{frames.stamp(idx)}|{getattr(det, 'config_id', None)}"
    return stamp, Path(cache_dir) / (hashlib.sha1(stamp.encode()).hexdigest()[:16] + ".npz")


def default_policy(alpha):
    """Foreground policy when none is given: renderer alpha if it varies, else the person segmenter.
    A flat border alone never selects the border-colour threshold."""
    return "alpha" if alpha is not None and alpha.min() != alpha.max() else "segmenter"


def detect_cached(frames, idx, det, cache_dir):
    """Raw detections for one frame; cached by input identity and detector configuration.
    Detectors without a config_id (tests, mocks) are not cached."""
    cid = getattr(det, "config_id", None)
    stamp, f = cache_path(frames, idx, det, cache_dir)
    bits = ("mpseg", "nonbg", "bright", "dark_raw")
    if cid and f.exists():
        z = np.load(f, allow_pickle=False); h, w = z["shape"]
        unpack = lambda a: np.unpackbits(a)[: h * w].reshape(h, w).astype(bool)
        d = {k: unpack(z[k]) for k in bits}
        n = int(z["n_inst"])
        d["inst"] = np.unpackbits(z["inst"])[: n * h * w].reshape(n, h, w).astype(bool)
        d["alpha"] = unpack(z["alpha"]) if bool(z["has_alpha"]) else None
        d.update(lm=z["lm"], fm=z["fm"], fmat=z["fmat"], conf=z["conf"], n_pose=int(z["n_pose"]),
                 face_src=str(z["face_src"]), flat_frac=float(z["flat_frac"]), pixhash=str(z["pixhash"]),
                 shape=(int(h), int(w)))
        return d
    img, alpha = frames.get(idx, alpha=True)
    import inspect
    takes_alpha = len(inspect.signature(det).parameters) >= 2
    d = det(img, alpha) if takes_alpha else det(img)          # mocks may take only the image
    d["shape"] = img.shape[:2]
    if cid:
        tmp = f.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **{k: np.packbits(d[k]) for k in bits}, inst=np.packbits(d["inst"]),
                            n_inst=len(d["inst"]), conf=d["conf"], lm=d["lm"], fm=d["fm"], fmat=d["fmat"],
                            n_pose=d["n_pose"], face_src=d["face_src"], flat_frac=d["flat_frac"],
                            pixhash=d["pixhash"], has_alpha=d["alpha"] is not None,
                            alpha=np.packbits(d["alpha"] if d["alpha"] is not None else np.zeros(1, bool)),
                            shape=np.array(img.shape[:2]), stamp=stamp)
        tmp.replace(f)
    return d


def prepare(d, policy):
    """Foreground mask, masked dark pixels and person count on top of raw detections."""
    if "mask" not in d:
        d["mask"], d["fg_method"] = foreground(d, policy)
    d["dark"] = d.get("dark_raw", np.zeros(d["shape"], bool)) & d["mask"]
    d["people"] = people(d)
    return d


# ---------------------------------------------------------------- per-image measures
def dist(a, b):
    return float(np.hypot(*(np.asarray(a)[:2] - np.asarray(b)[:2])))


def fin(*p):
    return all(np.isfinite(q).all() for q in p)


def seg_cross(a, b, c, d):
    o = lambda p, q, r: np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return o(a, b, c) != o(a, b, d) and o(c, d, a) != o(c, d, b)


def run_along(mask, c, n, reach):
    """Mask run through point c along unit n: (length, end points, touches frame edge) or None."""
    s = np.arange(-reach, reach + 1)
    q = np.rint(c[None] + s[:, None] * n[None]).astype(int)
    h, w = mask.shape
    inside = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    v = np.zeros(len(s), bool); v[inside] = mask[q[inside, 1], q[inside, 0]]
    if not v[reach]:
        return None
    lo = hi = reach
    while lo > 0 and v[lo - 1]:
        lo -= 1
    while hi < len(s) - 1 and v[hi + 1]:
        hi += 1
    edge = not inside[max(lo - 1, 0)] or not inside[min(hi + 1, len(s) - 1)] or lo == 0 or hi == len(s) - 1
    return float(hi - lo + 1), (c + s[lo] * n, c + s[hi] * n), edge


def first(*r):
    return next((x for x in r if x), None)


def image_measures(d):
    """Per-image quantities: value (nan if not measurable) and reason ("ok" or why not)."""
    h, w = d["shape"]; lm = d["lm"]; mask = d["mask"]; fm = d["fm"]
    P = {}
    for k, i in LM.items():
        p = lm[i]
        ok = np.isfinite(p).all() and p[3] >= VIS and p[4] >= VIS and 0 <= p[0] < w and 0 <= p[1] < h
        P[k] = p[:2] if ok else np.array([np.nan, np.nan])
    m, why, geo = {}, {}, {"P": P, "lines": {}, "slope": {}}

    def put(name, val, reason=None):
        ok = reason is None and val is not None and np.isfinite(val)
        m[name] = float(val) if ok else np.nan
        why[name] = "ok" if ok else (reason or "not_finite")

    def need(*names):
        miss = [k for k in names if not np.isfinite(P[k]).all()]
        return "invisible:" + "+".join(miss) if miss else None

    sh_mid = (P["sh_l"] + P["sh_r"]) / 2; hip_mid = (P["hip_l"] + P["hip_r"]) / 2
    ear_mid = (P["ear_l"] + P["ear_r"]) / 2
    sw = dist(P["sh_l"], P["sh_r"])
    face_ok = np.isfinite(fm).all()
    face = float(np.linalg.norm(fm[FM_EYE[0]] - fm[FM_EYE[1]])) if face_ok else np.nan   # 3D, yaw invariant
    eye_c = fm[list(FM_EYE), :2].mean(axis=0) if face_ok else np.array([np.nan, np.nan])
    chin = fm[FM_CHIN, :2] if face_ok else np.array([np.nan, np.nan])
    R = d["fmat"][:3, :3]
    put("head_yaw_deg", np.degrees(np.arctan2(R[0, 2], R[2, 2])) if face_ok else np.nan, None if face_ok else "no_face")
    put("head_pitch_deg", np.degrees(np.arcsin(np.clip(-R[1, 2], -1, 1))) if face_ok else np.nan,
        None if face_ok else "no_face")
    ## hand over the face: any pose hand landmark (presence >= 0.5) within 0.8 face sizes of the face centre
    hands = lm[HAND]; near = False
    if face_ok:
        near = bool((np.hypot(*(hands[:, :2] - fm[:, :2].mean(0)).T)[hands[:, 4] >= 0.5] < 0.8 * face).any())
    face_bad = None if face_ok and not near else ("no_face" if not face_ok else "hand_near_face")
    torso_yaw = abs(lm[11, 2] - lm[12, 2]) / sw if sw >= 1 else np.nan
    put("torso_yaw", torso_yaw, need("sh_l", "sh_r"))
    frontal = None   # torso-frontal gating is per sequence, in compare() (MediaPipe z proved unusable)
    arms = [(P[f"sh_{s}"], P[f"el_{s}"]) for s in "lr"] + [(P[f"el_{s}"], P[f"wr_{s}"]) for s in "lr"]
    arms += [(lm[a, :2], lm[b, :2]) for a, b in ((15, 19), (16, 20), (15, 17), (16, 18))
             if lm[a, 4] >= 0.5 and lm[b, 4] >= 0.5]                       # hands (presence only)
    crosses = lambda p, q: any(fin(a, b) and seg_cross(a, b, p, q) for a, b in arms)

    # ---- framing (pixels; normalised by H in compare)
    put("face_size", face, face_bad)
    put("eye_span_pose", dist(lm[2], lm[5]) if fin(P["eye_l"], P["eye_r"]) else np.nan,
        first(need("eye_l", "eye_r"), "hand_near_face" if near else None))
    put("head_x", eye_c[0], face_bad); put("head_y", eye_c[1], face_bad)
    put("shoulder_width", sw, need("sh_l", "sh_r"))
    put("shoulder_x", sh_mid[0], need("sh_l", "sh_r")); put("shoulder_y", sh_mid[1], need("sh_l", "sh_r"))
    tc = (sh_mid + hip_mid) / 2; r = need("sh_l", "sh_r", "hip_l", "hip_r")
    put("torso_x", tc[0], r); put("torso_y", tc[1], r)
    ys, xs = np.nonzero(mask); has = len(xs) > 0
    put("mask_area", np.sqrt(mask.sum()) if has else np.nan, None if has else "empty_mask")
    for k, v, edge in (("bbox_left", xs.min() if has else np.nan, has and xs.min() == 0),
                       ("bbox_right", xs.max() + 1 if has else np.nan, has and xs.max() == w - 1),
                       ("bbox_top", ys.min() if has else np.nan, has and ys.min() == 0)):
        put(k, v, "empty_mask" if not has else ("touches_frame_edge" if edge else None))
    if face_ok:
        x0, x1 = int(max(eye_c[0] - face, 0)), int(min(eye_c[0] + face, w - 1)) + 1
        col = np.nonzero(mask[: max(int(eye_c[1]), 1), x0:x1].any(axis=1))[0]
        put("head_top_y", col.min() if len(col) else np.nan,
            ("touches_frame_edge" if col.min() == 0 else None) if len(col) else "no_head_mask")
    else:
        put("head_top_y", np.nan, "no_face")

    # ---- proportions (scale free)
    put("sw_over_face", sw / face if face > 0 else np.nan, first(need("sh_l", "sh_r"), face_bad, frontal))
    put("neck_ear_over_face", dist(ear_mid, sh_mid) / face if face > 0 else np.nan,
        first(need("sh_l", "sh_r", "ear_l", "ear_r"), face_bad, frontal))
    ## shoulder-line normal pointing up the torso: away from the hips, else image-up. Never oriented by
    ## the chin or nose, so a chin below the shoulder line gives a negative neck height
    up = np.array([np.nan, np.nan])
    if fin(P["sh_l"], P["sh_r"]) and sw >= 1:
        u = (P["sh_l"] - P["sh_r"]) / sw; up = np.array([u[1], -u[0]])
        down = (hip_mid - sh_mid) if fin(hip_mid) else np.array([0.0, 1.0])
        if down @ up > 0:
            up = -up
    geo["up"] = up
    chin_h = float((chin - sh_mid) @ up) if fin(chin, up) else np.nan
    put("neck_chin_over_face", chin_h / face if face > 0 else np.nan, first(need("sh_l", "sh_r"), face_bad, frontal))
    put("neck_ear_over_sw", dist(ear_mid, sh_mid) / sw if sw > 0 else np.nan,
        first(need("sh_l", "sh_r", "ear_l", "ear_r"), face_bad, frontal))
    put("torso_over_sw", dist(sh_mid, hip_mid) / sw if sw > 0 else np.nan, first(need("sh_l", "sh_r", "hip_l", "hip_r"), frontal))
    put("hip_lm_over_sw", dist(P["hip_l"], P["hip_r"]) / sw if sw > 0 else np.nan,
        first(need("sh_l", "sh_r", "hip_l", "hip_r"), frontal))
    for s in "lr":
        a, b, c = P["sh_" + s], P["el_" + s], P["wr_" + s]
        i0, i1, i2 = LM["sh_" + s], LM["el_" + s], LM["wr_" + s]
        plane = lambda i, j, p, q: None if abs(lm[i, 2] - lm[j, 2]) <= 0.5 * dist(p, q) else "foreshortened"
        put(f"upper_arm_{s}_over_sw", dist(a, b) / sw if sw > 0 else np.nan,
            first(need("sh_l", "sh_r", "el_" + s), frontal, plane(i0, i1, a, b)))
        put(f"forearm_{s}_over_sw", dist(b, c) / sw if sw > 0 else np.nan,
            first(need("sh_l", "sh_r", "el_" + s, "wr_" + s), frontal, plane(i1, i2, b, c)))

    ## shoulder slope and neck-base height from the silhouette top contour above each shoulder
    ## head limit for the upward scans: the chin, else 0.9 x the pose mouth height above the shoulder line
    head_h = chin_h
    if not np.isfinite(head_h) and fin(up) and min(lm[9, 4], lm[10, 4]) >= VIS:
        head_h = 0.9 * float(((lm[9, :2] + lm[10, :2]) / 2 - sh_mid) @ up)
    base_r = first(need("sh_l", "sh_r"), frontal, None if np.isfinite(head_h) else "no_head_reference",
                   "chin_not_above_shoulder_line" if np.isfinite(head_h) and head_h <= 0 else None)
    for s, sign in (("l", 1), ("r", -1)):
        hs, reason = [], base_r
        if reason is None and not (fin(P["el_" + s]) and (P["el_" + s] - sh_mid) @ up < -0.1 * sw):
            reason = "elbow_not_below_shoulder"      # raised arm: the contour above the shoulder is the arm
        if reason is None:
            u = (P["sh_l"] - P["sh_r"]) / sw
            for f in SLOPE_F:
                b0 = sh_mid + sign * u * f * sw / 2
                q = np.rint(b0[None] + np.arange(int(sw))[:, None] * up[None]).astype(int)
                inside = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
                v = inside.copy(); v[inside] = mask[q[inside, 1], q[inside, 0]]
                if not v[0]:
                    reason = "shoulder_outside_mask"; break
                hgt = int(np.argmin(v)) if not v.all() else len(v)      # first background pixel going up
                if not inside[min(hgt, len(v) - 1)]:
                    reason = "scan_reaches_frame_edge"; break
                if hgt >= 0.85 * head_h:
                    continue                    # this column runs into the head: no neck base visible here
                top = b0 + hgt * up
                if crosses(b0 + up * 0.08 * sw, top + up * 0.05 * sw):
                    reason = "arm_or_hand_over_shoulder"; break
                c = np.int32(np.clip(top - up * 4, 0, [w - 1, h - 1]))
                if d["dark"][max(c[1] - 3, 0):c[1] + 4, max(c[0] - 3, 0):c[0] + 4].mean() > 0.3:
                    reason = "hair_on_shoulder"; break
                hs.append((f * sw / 2, hgt, b0, top))
        if reason is None and len(hs) >= 3 and abs(hs[-1][0] - sw / 2) < 1e-6:
            x = np.array([q[0] for q in hs]); y = np.array([q[1] for q in hs])
            slope = -np.polyfit(x, y, 1)[0]
            put(f"shoulder_slope_{s}_deg", np.degrees(np.arctan(slope)))
            inner = abs(x[0] - SLOPE_F[0] * sw / 2) < 1e-6
            put(f"neck_base_{s}_over_face", y[0] / face if face > 0 and inner else np.nan,
                face_bad or (None if inner else "inner_column_runs_into_head"))
            geo["slope"][s] = [(q[2], q[3]) for q in hs]
        else:
            reason = reason or ("columns_run_into_head" if len(hs) < 3 else "outer_column_missing")
            put(f"shoulder_slope_{s}_deg", np.nan, reason)
            put(f"neck_base_{s}_over_face", np.nan, reason)

    # ---- silhouette widths: shoulder line, torso profile between shoulder line (t=0) and hip line (t=1)
    sil_sw, r_sw = np.nan, first(need("sh_l", "sh_r", "el_l", "el_r"), frontal)
    if r_sw is None:
        ## BOTH elbows at least 0.25 shoulder widths below the shoulder line (the higher one decides)
        if max((P["el_l"] - sh_mid) @ up, (P["el_r"] - sh_mid) @ up) > -0.25 * sw:
            r_sw = "elbow_not_below_shoulders"
        else:
            u = (P["sh_l"] - P["sh_r"]) / sw
            run = run_along(mask, sh_mid, u, int(1.5 * sw))
            r_sw = "axis_outside_mask" if run is None else ("touches_frame_edge" if run[2] else None)
            if r_sw is None:
                ## a forearm or hand crossing the scan near either end can extend the run (one in front
                ## of the chest cannot): test the outer 0.25 shoulder widths of each end
                e0, e1 = run[1]
                ends = [(e0 - 0.05 * sw * u, e0 + 0.25 * sw * u), (e1 - 0.25 * sw * u, e1 + 0.05 * sw * u)]
                fore = [(P[f"el_{s}"], P[f"wr_{s}"]) for s in "lr"] + arms[4:]   # forearms and hands
                if any(fin(a, b) and seg_cross(a, b, p, q) for a, b in fore for p, q in ends):
                    r_sw = "forearm_or_hand_at_shoulder_line_end"
            if r_sw is None:
                sil_sw = run[0]; geo["lines"]["sil_shoulder"] = (run[1], True)
    put("sil_shoulder_width_over_sw", sil_sw / sw if sw > 0 else np.nan, r_sw)
    put("sil_sw_over_face", sil_sw / face if face > 0 else np.nan, first(r_sw, face_bad))
    r = first(need("sh_l", "sh_r", "hip_l", "hip_r"), frontal)
    axis = hip_mid - sh_mid; L = float(np.hypot(*axis)) if r is None else 0.0
    for t in PROFILE_T:
        name = f"width_t{int(round(t * 100)):03d}"
        if r or L < 1:
            put(name, np.nan, r or "torso_axis_short"); continue
        n = np.array([-axis[1], axis[0]]) / L
        run = run_along(mask, sh_mid + t * axis, n, int(2 * sw))
        reason = None
        if run is None:
            reason = "axis_outside_mask"
        elif run[2]:
            reason = "touches_frame_edge"
        elif crosses(run[1][0] - 0.05 * sw * n, run[1][1] + 0.05 * sw * n):
            reason = "arm_or_hand_over_torso"
        put(name, run[0] / sw if run else np.nan, reason)
        if run:
            geo["lines"][name] = (run[1], reason is None)
    waist = [m[f"width_t{int(round(t * 100)):03d}"] for t in (0.4, 0.5, 0.6, 0.7)]
    wv = [x for x in waist if np.isfinite(x)]
    rw = None if len(wv) >= 2 else "waist_unmeasured(" + why["width_t050"] + ")"
    put("sw_over_waist_sil", 1 / min(wv) if not rw else np.nan, rw)
    put("sw_over_hip_sil", 1 / m["width_t100"] if np.isfinite(m["width_t100"]) else np.nan,
        None if np.isfinite(m["width_t100"]) else "hip_unmeasured(" + why["width_t100"] + ")")
    put("sil_sw_over_waist_sil", m["sil_shoulder_width_over_sw"] / min(wv) if not rw else np.nan,
        first(rw, None if np.isfinite(sil_sw) else "sil_shoulder:" + r_sw))
    put("sil_sw_over_hip_sil", m["sil_shoulder_width_over_sw"] / m["width_t100"]
        if np.isfinite(m["width_t100"]) and np.isfinite(sil_sw) else np.nan,
        first(None if np.isfinite(m["width_t100"]) else "hip_unmeasured", None if np.isfinite(sil_sw) else "sil_shoulder:" + str(r_sw)))
    ## arm or hand over the torso region (for the torso IoU): an elbow inside the widened quad, or any
    ## forearm or hand segment with a point inside it or crossing one of its edges (upper arms always start
    ## inside it, at the shoulder)
    ## the joint quad lies inside the body, so it is widened by TORSO_MARGIN shoulder widths on each side
    ## to contain the torso outline (silhouette shoulder and hip widths are about 1.2-1.5 joint widths)
    quad = np.full((4, 2), np.nan, np.float32)
    if fin(P["sh_l"], P["sh_r"], P["hip_l"], P["hip_r"]) and sw >= 1 and dist(P["hip_l"], P["hip_r"]) >= 1:
        us = (P["sh_l"] - P["sh_r"]) / sw; uh = (P["hip_l"] - P["hip_r"]) / dist(P["hip_l"], P["hip_r"])
        e = TORSO_MARGIN * sw
        quad = np.array([P["sh_l"] + e * us, P["sh_r"] - e * us, P["hip_r"] - e * uh, P["hip_l"] + e * uh], np.float32)
    over = fin(*quad) and (any(fin(a, b) and seg_hits_poly(a, b, quad) for a, b in arms[2:]) or
                           any(fin(P[f"el_{s}"]) and cv2.pointPolygonTest(quad, tuple(map(float, P[f"el_{s}"])), False) > 0
                               for s in "lr"))
    geo["arm_over_torso"] = bool(over); geo["quad"] = quad if fin(*quad) else None
    geo["face"] = (eye_c, chin, face)
    return m, why, geo


def seg_hits_poly(a, b, poly):
    if any(cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), False) > 0 for p in (a, b, (a + b) / 2)):
        return True
    return any(seg_cross(a, b, poly[k], poly[(k + 1) % len(poly)]) for k in range(len(poly)))


# ---------------------------------------------------------------- comparison
KIND = {}  # measure -> (group, kind) kind: log | pos (difference / H) | deg (difference)
for k in ("face_size", "eye_span_pose", "shoulder_width", "mask_area"):
    KIND[k] = ("framing", "log")
for k in ("head_x", "head_y", "shoulder_x", "shoulder_y", "torso_x", "torso_y", "head_top_y", "bbox_left",
          "bbox_right", "bbox_top"):
    KIND[k] = ("framing", "pos")
for k in ("sw_over_face", "neck_ear_over_face", "neck_chin_over_face", "neck_ear_over_sw", "neck_base_l_over_face",
          "neck_base_r_over_face", "torso_over_sw", "hip_lm_over_sw", "sw_over_waist_sil", "sw_over_hip_sil",
          "sil_sw_over_waist_sil", "sil_sw_over_hip_sil", "sil_shoulder_width_over_sw", "sil_sw_over_face",
          "upper_arm_l_over_sw", "upper_arm_r_over_sw", "forearm_l_over_sw", "forearm_r_over_sw"):
    KIND[k] = ("proportions", "log")
for k in ("shoulder_slope_l_deg", "shoulder_slope_r_deg"):
    KIND[k] = ("proportions", "deg")
## chin-to-shoulder-line height can approach zero (leaning toward the camera): compare as a difference
## in face-size units, not a log ratio
for k in ("neck_chin_over_face", "neck_base_l_over_face", "neck_base_r_over_face"):
    KIND[k] = ("proportions", "diff")
for t in PROFILE_T:
    KIND[f"width_t{int(round(t * 100)):03d}"] = ("shape", "log")
## shoulder slopes are not yaw- or pitch-gated: torso yaw shifts both sides alike when the poses match,
## and the head only limits the upward scan
FRONTAL_GATED = {k for k, (g, kind) in KIND.items() if g != "framing" and k not in (
    "neck_chin_over_face", "neck_ear_over_face", "shoulder_slope_l_deg", "shoulder_slope_r_deg")}
PITCH_GATED = {"neck_chin_over_face", "neck_ear_over_face", "neck_ear_over_sw", "neck_base_l_over_face",
               "neck_base_r_over_face"}
## known photo-vs-clay or pose confounds: reported, never part of a verdict
FLAGGED = {"head_top_y": "source includes hair, render is bald", "bbox_top": "source includes hair",
           "bbox_left": "arms dominate (pose, not framing)", "bbox_right": "arms dominate (pose, not framing)",
           "mask_area": "arms, hair and dress mix into the area",
           "shoulder_width": "mixes framing with the shoulder proportion",
           "eye_span_pose": "pose-model eye points shrink on large clay faces (see README); use face_size",
           "hip_lm_over_sw": "MediaPipe hip point sits 0.13-0.22 shoulder widths above the true hip joint on clay",
           "width_t010": "hair can reach the upper torso in the source",
           "neck_ear_over_sw": "divides by the pose shoulder width (see sw_over_face)",
           "sw_over_face": "pose shoulder points do not follow the true joint span on clay (0.94 and 0.78 on two test rigs); "
                           "use sil_sw_over_face",
           "sw_over_waist_sil": "uses the pose shoulder width (see sw_over_face)",
           "sw_over_hip_sil": "uses the pose shoulder width (see sw_over_face)",
           "torso_over_sw": "pose hip points sit well above the true hip joints on clay; pose shoulder width",
           "neck_ear_over_face": "pose ear points on a bald clay head vs hair-covered ears; weaker than neck_chin_over_face"}
KEYS = {  # verdict measures per block
    "framing": ["face_size", "head_x", "head_y", "shoulder_y"],
    "proportions": ["sil_sw_over_face", "neck_chin_over_face", "shoulder_slope_l_deg", "shoulder_slope_r_deg",
                    "sil_sw_over_waist_sil", "sil_sw_over_hip_sil"],
    "shape": ["iou_aligned", "iou_aligned_torso"],
}
MATERIAL = {"log": 0.05, "pos": 0.01, "deg": 3.0, "diff": 0.1, "iou": 0.03}   # smallest difference worth reporting
## absolute limits on the median per-frame error vs the SOURCE (log ratio, fraction of H, face units,
## degrees, 1 - IoU). Judgement values for "visibly off", not fitted to viewer ratings; the waist and hip
## ratios allow for clothing in the source. A render beyond them fails even if the reference is as bad.
ABS_LIMIT = {"face_size": 0.10, "head_x": 0.02, "head_y": 0.02, "shoulder_y": 0.02,
             "sil_sw_over_face": 0.10, "neck_chin_over_face": 0.25, "shoulder_slope_l_deg": 8.0,
             "shoulder_slope_r_deg": 8.0, "sil_sw_over_waist_sil": 0.15, "sil_sw_over_hip_sil": 0.15,
             "iou_aligned": 0.25, "iou_aligned_torso": 0.20}
BLOCK = 12                      # frames per time block (0.5 s at 24 fps): bootstrap unit and coverage unit
MIN_PAIRS, MIN_BLOCKS = 12, 3   # below either, a measure is INCONCLUSIVE
PLAIN = {"sil_sw_over_face": "shoulder width (silhouette)/face", "sil_sw_over_waist_sil": "shoulder/waist width (silhouette)",
         "sil_sw_over_hip_sil": "shoulder/hip width (silhouette)", "face_size": "face size", "head_x": "head x", "head_y": "head height", "shoulder_y": "shoulder-line height",
         "sw_over_face": "shoulder width/face", "neck_chin_over_face": "chin-to-shoulder-line (neck)/face",
         "shoulder_slope_l_deg": "left shoulder slope", "shoulder_slope_r_deg": "right shoulder slope",
         "sw_over_waist_sil": "shoulder/waist width", "sw_over_hip_sil": "shoulder/hip width",
         "iou_aligned": "silhouette IoU (aligned)", "iou_aligned_torso": "torso IoU (aligned, inside torso quad)"}


def similarity(src, dst):
    """Least-squares 2D similarity mapping src points onto dst points, as a 2x3 matrix."""
    s = src[:, 0] + 1j * src[:, 1]; d = dst[:, 0] + 1j * dst[:, 1]
    sc = s - s.mean()
    a = ((d - d.mean()) * np.conj(sc)).sum() / (np.abs(sc) ** 2).sum(); b = d.mean() - a * s.mean()
    return np.array([[a.real, -a.imag, b.real], [a.imag, a.real, b.imag]])


def iou(a, b, region=None):
    if region is not None:
        a, b = a & region, b & region
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else np.nan


def turned(m, level):
    """Torso-frontal gate: 2D shoulder width / 3D face size below 80% of the sequence's 90th percentile.
    An unknown level is an explicit reason, never a silent pass."""
    if level is None:
        return "frontal_level_unknown"
    if not np.isfinite(m["sw_over_face"]):
        return "frontal_unknown"
    return "torso_turned" if m["sw_over_face"] < 0.8 * level else None


SHAPE_ROWS = ("iou_raw", "iou_aligned", "iou_aligned_torso")


def missing_rows(reason):
    return [(g, k, np.nan, np.nan, np.nan, reason) for k, (g, kind) in KIND.items()] + \
           [("shape", k, np.nan, np.nan, np.nan, reason) for k in SHAPE_ROWS]


def common_waist(ms, mr, ws, wr):
    """Waist = narrowest of the t=0.4..0.7 sections valid on BOTH sides (at least 2), so the two
    ratios are taken over the same torso sections."""
    names = [f"width_t{int(round(t * 100)):03d}" for t in WAIST_T]
    com = [n for n in names if np.isfinite(ms[n]) and np.isfinite(mr[n])]
    for m, w in ((ms, ws), (mr, wr)):
        for k, num in (("sil_sw_over_waist_sil", "sil_shoulder_width_over_sw"), ("sw_over_waist_sil", None)):
            top = m[num] if num else 1.0
            if not np.isfinite(top):
                m[k], w[k] = np.nan, "sil_shoulder:" + w[num]
            elif len(com) < 2:
                m[k], w[k] = np.nan, f"waist_common_sections_{len(com)}_of_4"
            else:
                m[k], w[k] = top / min(m[n] for n in com), "ok"


def compare(S, R, H, lv_s=None, lv_r=None):
    """Per-frame rows (group, measure, source, render, delta, reason) for one frame pair."""
    (ds, ms, ws, gs), (dr, mr, wr, gr) = S, R
    if ds["mask"].shape != dr["mask"].shape:
        raise ValueError(f"image size differs: source {ds['mask'].shape} vs render {dr['mask'].shape}")
    refuse = [f"{side}:multiple_people({d['people']})" for side, d in (("src", ds), ("ren", dr)) if d.get("people", 1) > 1]
    if refuse:
        return missing_rows(";".join(refuse)), None
    ms, mr, ws, wr = dict(ms), dict(mr), dict(ws), dict(wr)
    common_waist(ms, mr, ws, wr)
    rows = []
    pitch = abs(ms["head_pitch_deg"] - mr["head_pitch_deg"])
    ts, tr = turned(ms, lv_s), turned(mr, lv_r)
    for k, (g, kind) in KIND.items():
        a, b = ms[k], mr[k]
        r = [f"src:{ws[k]}"] * (ws[k] != "ok") + [f"ren:{wr[k]}"] * (wr[k] != "ok")
        if not r and k in FRONTAL_GATED:
            r = [f"src:{ts}"] * bool(ts) + [f"ren:{tr}"] * bool(tr)
        if not r and k in PITCH_GATED and not pitch <= 15:
            r = ["head_pitch_mismatch" if np.isfinite(pitch) else "no_head_pitch"]
        r = ";".join(r) or "ok"
        if r != "ok":
            dv = np.nan
        else:
            dv = np.log(b / a) if kind == "log" else ((b - a) / H if kind == "pos" else b - a)   # deg, diff
        if kind == "pos":
            a, b = a / H, b / H
        rows.append((g, k, a, b, dv, r))
    # shape: IoU raw, after a least-squares similarity on shoulders and hips, and inside the source torso quad
    empty = [f"{side}:empty_mask" for side, d in (("src", ds), ("ren", dr)) if not d["mask"].any()]
    rows.append(("shape", "iou_raw", np.nan, np.nan, np.nan if empty else iou(ds["mask"], dr["mask"]), ";".join(empty) or "ok"))
    keys = ["sh_l", "sh_r", "hip_l", "hip_r"]
    miss = [f"{side}:{k}" for side, g in (("src", gs), ("ren", gr)) for k in keys if not fin(g["P"][k])]
    M, r = None, ";".join(empty) or ("invisible:" + "+".join(miss) if miss else None)
    if r is None:
        src_pts = np.array([gs["P"][k] for k in keys]); ren_pts = np.array([gr["P"][k] for k in keys])
        M = similarity(ren_pts, src_pts)
        res = np.sqrt(np.mean(np.sum((ren_pts @ M[:, :2].T + M[:, 2] - src_pts) ** 2, axis=1)))
        if res > 0.25 * dist(gs["P"]["sh_l"], gs["P"]["sh_r"]):
            r, M = "torso_fit_residual", None     # the four torso points do not agree on one similarity
    if r is not None:
        rows += [("shape", "iou_aligned", np.nan, np.nan, np.nan, r), ("shape", "iou_aligned_torso", np.nan, np.nan, np.nan, r)]
    else:
        h, w = ds["mask"].shape
        warped = cv2.warpAffine(dr["mask"].astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST) > 0
        rows.append(("shape", "iou_aligned", np.nan, np.nan, iou(ds["mask"], warped), "ok"))
        band = np.zeros((h, w), np.uint8)
        cv2.fillPoly(band, [np.rint(gs["quad"]).astype(np.int32)], 1)
        occl = [f"{side}:arm_or_hand_over_torso" for side, g in (("src", gs), ("ren", gr)) if g["arm_over_torso"]]
        rows.append(("shape", "iou_aligned_torso", np.nan, np.nan,
                     np.nan if occl else iou(ds["mask"], warped, band.astype(bool)), ";".join(occl) or "ok"))
    return rows, M


# ---------------------------------------------------------------- statistics and verdicts
def boot_ci(x, frames=None, block=BLOCK, boots=400, seed=0, min_blocks=MIN_BLOCKS):
    """95% CI of the median by a moving-block bootstrap over TIME: blocks are spans of `block`
    consecutive frame indices on the original grid (gaps stay gaps). None below min_blocks
    occupied blocks, so small samples never get a zero-width interval."""
    x = np.asarray(x, float)
    f = np.arange(len(x)) if frames is None else np.asarray(frames, int)
    ok = np.isfinite(x); x, f = x[ok], f[ok]
    if not len(x) or len(np.unique(f // block)) < min_blocks:
        return None
    o = np.argsort(f, kind="stable"); x, f = x[o], f[o]
    t0, t1 = int(f[0]), int(f[-1]); nb = int(np.ceil((t1 - t0 + 1) / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(t0 - block + 1, t1 + 1, size=(boots, nb))
    lo = np.searchsorted(f, starts); hi = np.searchsorted(f, starts + block)
    meds = []
    for a, b in zip(lo, hi):
        idx = np.concatenate([np.arange(p, q) for p, q in zip(a, b)])
        if len(idx):
            meds.append(np.median(x[idx]))
    if len(meds) < boots // 2:
        return None
    return [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]


def noise_sd(values, frames):
    """Per-frame repeatability: robust sd of successive differences / sqrt(2), consecutive frames only."""
    v = np.asarray(values, float); f = np.asarray(frames); ok = np.isfinite(v)
    d = np.diff(v[ok])[np.diff(f[ok]) == 1]
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)) if len(d) >= 5 else None


def stats(values, frames=None):
    v = np.asarray(values, float); ok = np.isfinite(v)
    f = np.arange(len(v)) if frames is None else np.asarray(frames)
    out = {"n": int(ok.sum()), "of": int(len(v)), "time_blocks": int(len(np.unique(f[ok] // BLOCK)))}
    if not ok.any():
        return out
    x = v[ok]; q = np.percentile(x, [10, 25, 50, 75, 90])
    out.update(median=float(q[2]), iqr=[float(q[1]), float(q[3])], p10_p90=[float(q[0]), float(q[4])],
               median_abs=float(np.median(np.abs(x))), median_ci95=boot_ci(x, f[ok]))
    if frames is not None:
        out["noise_sd"] = noise_sd(v, frames)
    return out


def err(k, v):
    v = np.asarray(v, float)
    return 1 - v if k.startswith("iou") else np.abs(v)


def describe(k, v):
    """Plain-language value of a signed per-measure delta."""
    if v is None or not np.isfinite(v):
        return "n/a"
    if k.startswith("iou"):
        return f"{v:.2f}"
    kind = KIND[k][1]
    if kind == "log":
        return f"{100 * (np.exp(v) - 1):+.0f}%"
    if kind == "deg":
        return f"{v:+.1f} deg"
    if kind == "diff":
        return f"{v:+.2f} face"
    return f"{100 * v:+.1f}% of H"


def assess(k, a, b, frames, nf):
    """One measure: render deltas a and reference deltas b (vs source), aligned with frames.
    Status PASS / FAIL / INCONCLUSIVE with the cause."""
    a, b, frames = np.asarray(a, float), np.asarray(b, float), np.asarray(frames)
    ok = np.isfinite(a) & np.isfinite(b); fa = frames[ok]
    blocks = int(len(np.unique(fa // BLOCK)))
    lim = ABS_LIMIT[k]
    row = {"paired": int(ok.sum()), "of": int(len(frames)), "time_blocks": blocks, "noise_floor": nf, "abs_limit": lim,
           "render_median": float(np.median(a[ok])) if ok.any() else None,
           "reference_median": float(np.median(b[ok])) if ok.any() else None}
    if ok.sum() < MIN_PAIRS or blocks < MIN_BLOCKS or nf is None:
        row.update(status="INCONCLUSIVE", cause="coverage" if nf is not None else "no_noise_floor")
        return row
    er, eb = err(k, a[ok]), err(k, b[ok])
    dif = er - eb; med = float(np.median(dif)); ci = boot_ci(dif, fa)
    thr = max(2 * nf, MATERIAL["iou" if k.startswith("iou") else KIND[k][1]])
    am, aci, bm, bci = float(np.median(er)), boot_ci(er, fa), float(np.median(eb)), boot_ci(eb, fa)
    row.update(error_minus_reference_median=med, ci95=ci, threshold=thr, render_abs_error_median=am,
               render_abs_error_ci95=aci, reference_abs_error_median=bm, reference_abs_error_ci95=bci)
    if ci is None or aci is None:
        row.update(status="INCONCLUSIVE", cause="coverage"); return row
    worse, off = med > thr and ci[0] > 0, aci[0] > lim
    row["worse_than_reference"], row["beyond_abs_limit"] = bool(worse), bool(off)
    row["reference_beyond_abs_limit"] = bool(bci is not None and bci[0] > lim)
    if worse or off:
        row.update(status="FAIL", cause="+".join(["worse_than_reference"] * worse + ["beyond_abs_limit"] * off))
    elif med > thr or am > lim:
        row.update(status="INCONCLUSIVE", cause="uncertain")
    else:
        row.update(status="PASS", cause="")
    return row


def assess_abs(k, b, frames):
    """Reference only: its absolute error vs the source."""
    b, frames = np.asarray(b, float), np.asarray(frames); ok = np.isfinite(b)
    blocks = int(len(np.unique(frames[ok] // BLOCK))); lim = ABS_LIMIT[k]
    row = {"n": int(ok.sum()), "of": int(len(b)), "time_blocks": blocks, "abs_limit": lim}
    if ok.sum() < MIN_PAIRS or blocks < MIN_BLOCKS:
        row.update(status="INCONCLUSIVE", cause="coverage"); return row
    e = err(k, b[ok]); am, aci = float(np.median(e)), boot_ci(e, frames[ok])
    row.update(abs_error_median=am, abs_error_ci95=aci, signed_median=float(np.median(b[ok])))
    if aci is None:
        row.update(status="INCONCLUSIVE", cause="coverage")
    elif aci[0] > lim:
        row.update(status="FAIL", cause="beyond_abs_limit")
    elif am > lim:
        row.update(status="INCONCLUSIVE", cause="uncertain")
    else:
        row.update(status="PASS", cause="")
    return row


def block_line(block, res):
    """Block status: FAIL if any measure fails; PASS if none is uncertain and at least half of the
    measures pass (the rest lacking data, listed); otherwise INCONCLUSIVE."""
    keys = KEYS[block]
    st = {k: res[k]["status"] for k in keys}
    off = lambda k, v: describe(k, v).lstrip("+")
    fails, nodata, unsure = [], [], []
    for k in keys:
        r = res[k]
        n = r.get("paired", r.get("n"))
        if st[k] == "FAIL":
            if "render_abs_error_median" in r:
                why = []
                if r.get("worse_than_reference"):
                    why.append("worse than ref")
                if r.get("beyond_abs_limit"):
                    why.append("beyond limit")
                if k.startswith("iou"):
                    fails.append(f"{PLAIN[k]} {1 - r['render_abs_error_median']:.2f} (ref {1 - r['reference_abs_error_median']:.2f}, "
                                 f"limit {1 - r['abs_limit']:.2f}; {', '.join(why)}; n={n})")
                else:
                    fails.append(f"{PLAIN[k]} off by {off(k, r['render_abs_error_median'])} (signed {describe(k, r['render_median'])}; "
                                 f"ref off by {off(k, r['reference_abs_error_median'])}; limit {off(k, r['abs_limit'])}; "
                                 f"{', '.join(why)}; n={n})")
            else:
                fails.append(f"{PLAIN[k]} off by {off(k, r['abs_error_median'])} (signed {describe(k, r['signed_median'])}; "
                             f"limit {off(k, r['abs_limit'])}; n={n})")
        elif st[k] == "INCONCLUSIVE":
            (nodata if r["cause"] in ("coverage", "no_noise_floor") else unsure).append(
                f"{PLAIN[k]} n={n}/{r['of']} in {r['time_blocks']} blocks" if r["cause"] != "uncertain"
                else f"{PLAIN[k]} (n={n})")
    n_pass = sum(v == "PASS" for v in st.values())
    if fails:
        status = "FAIL"
    elif not unsure and n_pass and 2 * n_pass >= len(keys):
        status = "PASS"
    else:
        status = "INCONCLUSIVE"
    text = f"{block} {status}"
    extra = []
    if status == "PASS":
        extra.append(f"{n_pass}/{len(keys)} measured")
    if unsure:
        extra.append("uncertain: " + ", ".join(unsure))
    if nodata:
        extra.append("too little data: " + ", ".join(nodata))
    if fails:
        text += ": " + "; ".join(fails)
    if extra:
        text += " (" + "; ".join(extra) + ")"
    return status, text


def verdict(label, per, ref_per, frames, floors, windows=None, ref_label="reference"):
    """Per-render verdict on the whole run and on each window, vs the reference render and vs
    absolute limits on the source. Returns dict with 'line' (whole run) and 'lines' (all)."""
    frames = np.asarray(frames)
    spans = {"all": (int(frames.min()), int(frames.max()))} | dict(windows or {})
    out, lines = {"windows": {}}, []
    for nm, (a, b) in spans.items():
        sel = (frames >= a) & (frames <= b)
        blk = {}
        for block, keys in KEYS.items():
            res = {k: assess(k, np.asarray(per[k], float)[sel], np.asarray(ref_per[k], float)[sel], frames[sel],
                             floors.get(k)) for k in keys}
            status, text = block_line(block, res)
            blk[block] = {"status": status, "text": text, "measures": res}
        out["windows"][nm] = {"range": [a, b], "frames": int(sel.sum()), **blk}
    ## a failure confined to a window also fails the whole-run block
    for block in KEYS:
        bad = [nm for nm in spans if nm != "all" and out["windows"][nm][block]["status"] == "FAIL"]
        w = out["windows"]["all"][block]
        if bad and w["status"] != "FAIL":
            w["status"] = "FAIL"
            w["text"] = f"{block} FAIL in window {','.join(bad)} (whole run alone: {w['text'][len(block) + 1:]})"
    for nm, (a, b) in spans.items():
        lines.append(f"{label} [{nm} {a}-{b}]: " + " | ".join(out["windows"][nm][bk]["text"] for bk in KEYS))
    out["line"], out["lines"] = lines[0], lines
    for block in KEYS:
        out[block] = {"status": out["windows"]["all"][block]["status"]}
    return out


def reference_verdict(label, ref_per, frames, windows=None):
    """The reference itself vs absolute limits on the source (no relative part)."""
    frames = np.asarray(frames)
    spans = {"all": (int(frames.min()), int(frames.max()))} | dict(windows or {})
    out, lines = {"windows": {}}, []
    for nm, (a, b) in spans.items():
        sel = (frames >= a) & (frames <= b); blk = {}
        for block, keys in KEYS.items():
            res = {k: assess_abs(k, np.asarray(ref_per[k], float)[sel], frames[sel]) for k in keys}
            status, text = block_line(block, res)
            blk[block] = {"status": status, "text": text, "measures": res}
        out["windows"][nm] = {"range": [a, b], "frames": int(sel.sum()), **blk}
        lines.append(f"{label} (reference, vs source limits only) [{nm} {a}-{b}]: "
                     + " | ".join(blk[bk]["text"] for bk in KEYS))
    out["line"], out["lines"] = lines[0], lines
    return out


# ---------------------------------------------------------------- calibration against ground-truth bones
def calibrate(meas, gt_path, frames):
    gt = np.asarray(json.load(open(gt_path))["pixels"], float)
    res = {}
    for k, b in GT_BONES.items():
        off = []
        for i in frames:
            p = meas[i][2]["P"][k]
            if i >= len(gt) or not fin(p):
                continue
            g = gt[i]; u = g[GT_BONES["sh_l"]] - g[GT_BONES["sh_r"]]; span = np.hypot(*u); u = u / span
            up = np.array([u[1], -u[0]])
            if up @ (g[GT_HEAD] - g[GT_NECK]) < 0:
                up = -up
            o = p - g[b]; side = 1 if k.endswith("_l") else -1
            off.append([o[0], o[1], side * (o @ u) / span, (o @ up) / span, np.hypot(*o)])
        off = np.array(off)
        if len(off):
            res[k] = {"n": len(off), "dx_px_median": float(np.median(off[:, 0])), "dy_px_median": float(np.median(off[:, 1])),
                      "outward_frac_span_median": float(np.median(off[:, 2])), "up_frac_span_median": float(np.median(off[:, 3])),
                      "dist_px_median": float(np.median(off[:, 4])), "dist_px_p90": float(np.percentile(off[:, 4], 90)),
                      "scatter_px_mad": float(1.4826 * np.median(np.abs(off[:, :2] - np.median(off[:, :2], 0))))}
    ## do the measured lengths track the true projected lengths?  ratio measured / true per frame
    sw, neck_ear, neck_chin = [], [], []
    for i in frames:
        m, _, g = meas[i]; t = gt[i]
        tsw = np.hypot(*(t[75] - t[39])); tneck = np.hypot(*(t[GT_HEAD] - (t[75] + t[39]) / 2))
        if np.isfinite(m["sw_over_face"]):
            sw.append(m["sw_over_face"] * g["face"][2] / tsw)
        if np.isfinite(m["neck_ear_over_face"]):
            neck_ear.append(m["neck_ear_over_face"] * g["face"][2] / tneck)
        if np.isfinite(m["neck_chin_over_face"]):
            neck_chin.append(m["neck_chin_over_face"] * g["face"][2] / tneck)
    res["pose_shoulder_width_over_true_joint_span"] = stats(sw)
    res["neck_ear_px_over_true_head_to_shoulder_mid_px"] = stats(neck_ear)
    res["neck_chin_px_over_true_head_to_shoulder_mid_px"] = stats(neck_chin)
    return res


# ---------------------------------------------------------------- annotated sheet
def draw(img, d, m, g, other=None, M=None, label="", notes=()):
    out = img.copy()
    cs, _ = cv2.findContours(d["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, (0, 255, 0), 2)
    if other is not None:                                   # the other side's silhouette, torso-aligned
        h, w = other.shape
        om = other if M is None else cv2.warpAffine(other.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST) > 0
        cs, _ = cv2.findContours(om.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, (255, 0, 255), 2)
    P = g["P"]; pt = lambda p: tuple(int(v) for v in p)
    for a, b in [("sh_l", "sh_r"), ("hip_l", "hip_r"), ("sh_l", "el_l"), ("el_l", "wr_l"), ("sh_r", "el_r"), ("el_r", "wr_r")]:
        if fin(P[a], P[b]):
            cv2.line(out, pt(P[a]), pt(P[b]), (0, 220, 255), 2)
    eye_c, chin, face = g["face"]
    if fin(chin, P["sh_l"], P["sh_r"]):                      # chin-to-shoulder-line neck measure
        sm = (P["sh_l"] + P["sh_r"]) / 2; u = (P["sh_l"] - P["sh_r"]); u = u / np.hypot(*u)
        foot = sm + ((chin - sm) @ u) * u
        cv2.line(out, pt(chin), pt(foot), (0, 0, 255), 3)
    if np.isfinite(face):
        cv2.circle(out, pt(eye_c), int(face / 2), (255, 255, 255), 2)     # face size (3D eye-corner distance)
    for k in ("ear_l", "ear_r"):
        if fin(P[k]):
            cv2.circle(out, pt(P[k]), 5, (200, 200, 0), -1)
    for k, p in P.items():
        if fin(p) and k[:2] in ("sh", "el", "wr", "hi"):
            cv2.circle(out, pt(p), 7, (0, 0, 255) if k.endswith("_l") else (255, 0, 0), -1)
    if g.get("quad") is not None:                                  # torso quad (torso IoU region on the source)
        cv2.polylines(out, [np.rint(g["quad"]).astype(np.int32)], True, (0, 255, 255) if not g["arm_over_torso"]
                      else (0, 0, 160), 1)
    for name, ((p, q), ok) in g["lines"].items():
        cv2.line(out, pt(p), pt(q), (255, 255, 0) if ok else (110, 110, 110), 2)
    for s, seg in g["slope"].items():
        for b0, top in seg:
            cv2.line(out, pt(b0), pt(top), (255, 128, 0), 2); cv2.circle(out, pt(top), 4, (0, 140, 255), -1)
    ys, xs = np.nonzero(d["mask"])
    if len(xs):
        cv2.rectangle(out, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), (0, 128, 255), 2)
    for j, text in enumerate([label, *notes]):
        y = 44 + 40 * j
        cv2.putText(out, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6)
        cv2.putText(out, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return out


def write_sheet(path, rows, scale=0.5):
    tiles = [np.hstack([cv2.resize(t, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for t in r]) for r in rows]
    wmax = max(t.shape[1] for t in tiles)
    tiles = [np.pad(t, ((0, 0), (0, wmax - t.shape[1]), (0, 0))) for t in tiles]
    cv2.imwrite(str(path), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])


# ---------------------------------------------------------------- main
def parse_frames(spec, available):
    """Indices from '0-341' or '0,131,150'. With `available`, a request that is not fully available is an error."""
    if not spec:
        return sorted(available)
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b) + 1)) if b else {int(a)}
    if available is not None and not out <= set(available):
        raise SystemExit(f"requested frames not available: {span_text(sorted(out - set(available)))}")
    return sorted(out)


def make_test_copy(args):
    """Write a scaled and shifted copy of a video/folder: x' = s*x + dx, y' = s*y + dy."""
    src = Frames(args.make_test_copy[0], args.folder_base); out = Path(args.make_test_copy[1])
    out.mkdir(parents=True, exist_ok=True)
    idx = sorted(src.files); src.load(set(idx))
    dx, dy = map(float, args.shift.split(","))
    M = np.array([[args.scale, 0, dx], [0, args.scale, dy]])
    for i in idx:
        img = src.get(i); h, w = img.shape[:2]
        cv2.imwrite(str(out / f"f{i + args.folder_base:04d}.png"),
                    cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    (out / "transform.json").write_text(json.dumps({"scale": args.scale, "shift": [dx, dy]}) + "\n")
    print(f"wrote {len(idx)} frames to {out}")


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else round(float(o), 5)
    if isinstance(o, (np.integer, np.bool_)):
        return o.item()
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?")
    ap.add_argument("renders", nargs="*", help="[LABEL=]video or folder of fNNNN.png")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--label", action="append", default=[], help="labels for the renders, in order")
    ap.add_argument("--frames", help="source indices, e.g. 0-341 or 0,131,150 (default: every source frame); "
                                     "must be available in the source and in every render")
    ap.add_argument("--window", action="append", default=[], help="NAME=A-B verdict window (repeatable; "
                                                                  "default: thirds of the run)")
    ap.add_argument("--fps", action="append", default=[], help="LABEL=R frame rate of a folder input (label 'source' "
                                                               "for the source); folders without it are assumed "
                                                               "to run at the source rate")
    ap.add_argument("--pair-by-time", action="store_true", help="pair inputs of different rates by nearest time")
    ap.add_argument("--foreground", action="append", default=[],
                    help="LABEL=segmenter|alpha|flat, or source=... / renders=... (default: source segmenter; "
                         "renders alpha when the alpha channel varies, else segmenter)")
    ap.add_argument("--sheet-frames", help="frames for the annotated sheet (default: 6 spread frames)")
    ap.add_argument("--reference", help="render label the verdicts compare against (default: first render)")
    ap.add_argument("--noise-floor", type=Path, help="summary.json of a full run to take the reference noise floors "
                                                     "and frontal levels from")
    ap.add_argument("--gt", action="append", default=[], help="LABEL=pixels.json bone-head pixels for detector bias")
    ap.add_argument("--folder-base", type=int, default=1, help="file number of index 0 in folders (default 1)")
    ap.add_argument("--cache", type=Path, help="detection cache (default OUT/cache)")
    ap.add_argument("--pose-model", default=POSE_MODEL)
    ap.add_argument("--face-model", default=FACE_MODEL)
    ap.add_argument("--seg-model", default=SEG_MODEL)
    ap.add_argument("--detect-only", help="fill the cache for one input (video or folder) and exit")
    ap.add_argument("--make-test-copy", nargs=2, metavar=("SOURCE", "DIR"))
    ap.add_argument("--scale", type=float, default=0.9)
    ap.add_argument("--shift", default="30,-40")
    args = ap.parse_args()
    if args.make_test_copy:
        return make_test_copy(args)
    if args.detect_only:
        if not args.cache:
            ap.error("--detect-only needs --cache")
        args.cache.mkdir(parents=True, exist_ok=True)
        fr = Frames(args.detect_only, args.folder_base); det = Detector(args.pose_model, args.face_model, args.seg_model)
        idx = sorted(fr.files)
        fr.load({i for i in idx if not cache_path(fr, i, det, args.cache)[1].exists()})
        for i in idx:
            detect_cached(fr, i, det, args.cache)
        print(f"cached {len(idx)} frames of {fr.path}", file=sys.stderr)
        return
    if not (args.source and args.renders and args.out):
        ap.error("SOURCE, at least one RENDER and --out are required")
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.cache or args.out / "cache"; cache.mkdir(parents=True, exist_ok=True)
    fps = dict(x.split("=", 1) for x in args.fps)

    renders = []
    for j, spec in enumerate(args.renders):
        label, sep, path = spec.partition("=")
        if not sep or Path(spec).exists():
            label, path = Path(spec).name, spec
        label = args.label[j] if j < len(args.label) else label
        renders.append((label, Frames(path, args.folder_base, fps.get(label))))
    labels = [l for l, _ in renders]
    if len(set(labels)) != len(labels) or "source" in labels:
        ap.error("render labels must be unique and not 'source' (use --label)")
    ref = args.reference or labels[0]
    if ref not in labels:
        ap.error("--reference must name a render")
    source = Frames(args.source, args.folder_base, fps.get("source"))
    frames, plans = plan_frames(source, renders, args.frames, args.pair_by_time)
    if not frames:
        raise SystemExit("no source frames")
    for label, p in plans.items():
        c = p["coverage"]
        if c["missing_for_scored_frames"] or not c["count_matches"]:
            print(f"WARNING {label}: {c['present']} frames present, {c['expected']} expected; "
                  f"missing for scored frames: {c['missing_ranges'] or 'none'}", file=sys.stderr)
    ## image geometry must match: positions are fractions of the source height in one viewport
    shp = {"source": source.get(frames[0]).shape[:2]}
    for label, fr in renders:
        j = next((plans[label]["map"][i] for i in frames if plans[label]["map"][i] in fr.files), None)
        if j is not None:
            shp[label] = fr.get(j).shape[:2]
    if len(set(shp.values())) > 1:
        raise SystemExit(f"image sizes differ: {shp}; render at the source resolution and framing")

    policy = {"source": "segmenter"}
    fg = dict(x.split("=", 1) for x in args.foreground)
    for label, fr in renders:
        pol = fg.get(label, fg.get("renders", "auto"))
        if pol == "auto":
            j = next((plans[label]["map"][i] for i in frames if plans[label]["map"][i] in fr.files), None)
            pol = default_policy(fr.get(j, alpha=True)[1] if j is not None else None)
        policy[label] = pol
    policy["source"] = fg.get("source", "segmenter")
    for k, v in policy.items():
        if v not in ("segmenter", "alpha", "flat"):
            ap.error(f"--foreground {k}={v}: unknown policy")
    det = Detector(args.pose_model, args.face_model, args.seg_model)
    info = [["input", "frame", "input_index", "foreground", "people", "pose_detections", "face", "duplicate_of_previous"]]

    def run(fr, name, idxmap):
        out, prev, dups = {}, None, 0
        need = {idxmap[i] for i in frames if idxmap[i] in fr.files}
        fr.load({j for j in need if not cache_path(fr, j, det, cache)[1].exists()})
        for i in frames:
            j = idxmap[i]
            if j not in fr.files:
                out[i] = None
                info.append([name, i, j, "missing", "", "", "", ""]); continue
            d = prepare(detect_cached(fr, j, det, cache), policy[name])
            dup = d["pixhash"] == prev; dups += dup; prev = d["pixhash"]
            out[i] = (d, *image_measures(d))
            info.append([name, i, j, d["fg_method"], d["people"], d["n_pose"], d["face_src"], int(dup)])
        fr.cache.clear()
        rows = [r for r in info if r[0] == name]
        meth = {}
        for r in rows:
            meth[r[3]] = meth.get(r[3], 0) + 1
        log = {"foreground_policy": policy[name], "foreground_methods": meth,
               "frames_with_several_people": sum(1 for r in rows if r[4] not in ("", 1)),
               "frames_without_pose": sum(1 for r in rows if r[5] == 0),
               "face_method": {k: sum(1 for r in rows if r[6] == k) for k in ("head_crop", "full_frame", "none")},
               "identical_consecutive_frames": int(dups)}
        print(f"detected {name}: {len(need)} frames", file=sys.stderr)
        return out, log

    S, slog = run(source, "source", {i: i for i in frames})
    prior = json.loads(args.noise_floor.read_text()) if args.noise_floor else {}
    level_from = {}

    def level(Q, name):
        v = np.array([Q[i][1]["sw_over_face"] for i in frames if Q[i] is not None]); v = v[np.isfinite(v)]
        if len(v) >= 30:
            level_from[name] = f"own ({len(v)} frames)"
            return float(np.percentile(v, 90))
        lv = prior.get("frontal_levels", {}).get(name)
        level_from[name] = "imported from --noise-floor" if lv is not None else \
            "unknown: frontal-gated measures invalid (pass --noise-floor with a level for this label)"
        return lv
    levels = {"source": level(S, "source")}
    H = shp["source"][0]
    windows = {}
    for spec in args.window:
        nm, _, rg = spec.partition("="); a, _, b = rg.partition("-"); windows[nm] = (int(a), int(b))
    if not windows and len(frames) >= 90:
        windows = {n: (int(x[0]), int(x[-1])) for n, x in zip(("first_third", "middle_third", "last_third"),
                                                              np.array_split(np.array(frames), 3))}
    sheet_frames = parse_frames(args.sheet_frames, frames) if args.sheet_frames else \
        [frames[int(k)] for k in np.linspace(0, len(frames) - 1, min(6, len(frames)))]
    sheet = {i: [draw(source.get(i), S[i][0], S[i][1], S[i][3], label=f"source {i}")] for i in sheet_frames}

    report = {"version": VERSION, "source": str(args.source),
              "frames": {"first": frames[0], "last": frames[-1], "count": len(frames), "explicit": bool(args.frames)},
              "image_size": list(shp["source"]), "reference": ref,
              "detectors": {**det.config, "config_id": det.config_id, "visibility_presence_min": VIS},
              "source_detection": slog, "flagged_measures": FLAGGED, "verdict_measures": KEYS,
              "abs_limits": ABS_LIMIT, "material": MATERIAL,
              "coverage_rule": {"min_paired_frames": MIN_PAIRS, "min_time_blocks": MIN_BLOCKS, "block_frames": BLOCK},
              "windows": windows, "renders": {}, "verdicts": {}}
    tsv = [["frame", "render", "group", "measure", "source", "render_value", "delta", "valid", "reason"]]
    pers = {}
    for label, fr in renders:
        R, rlog = run(fr, label, plans[label]["map"])
        levels[label] = level(R, label)
        per, reasons = {}, {}
        for i in frames:
            if R[i] is None:
                rows, M = missing_rows("ren:frame_missing"), None
            else:
                rows, M = compare(S[i], R[i], H, levels["source"], levels[label])
            for g, k, a, b, dv, r in rows:
                per.setdefault((g, k), []).append(dv)
                if r != "ok":
                    reasons.setdefault(k, {}).setdefault(r, 0); reasons[k][r] += 1
                tsv.append([i, label, g, k, fmt(a), fmt(b), fmt(dv), int(np.isfinite(dv)), r])
            if i in sheet:
                if R[i] is None:
                    sheet[i].append(np.zeros_like(sheet[i][0])); continue
                val = {k: v for g, k, a, b, v, r in rows}
                notes = [f"face {describe('face_size', val['face_size'])}  IoU {val['iou_raw']:.2f}/{val['iou_aligned']:.2f}",
                         f"sil sw/face {describe('sil_sw_over_face', val['sil_sw_over_face'])} neck {describe('neck_chin_over_face', val['neck_chin_over_face'])}",
                         f"slope L {describe('shoulder_slope_l_deg', val['shoulder_slope_l_deg'])} R {describe('shoulder_slope_r_deg', val['shoulder_slope_r_deg'])}"]
                sheet[i].append(draw(fr.get(plans[label]["map"][i]), R[i][0], R[i][1], R[i][3], S[i][0]["mask"],
                                     None if M is None else cv2.invertAffineTransform(M), f"{label} {i}", notes))
        pers[label] = {k: v for (g, k), v in per.items()}
        summ = {}
        for (g, k), v in per.items():
            summ.setdefault(g, {})[k] = {**stats(v, frames), "invalid_reasons": dict(sorted(
                reasons.get(k, {}).items(), key=lambda x: -x[1])[:5])}
            if k in FLAGGED:
                summ[g][k]["flag"] = FLAGGED[k]
        win = {}
        for nm, (a, b) in windows.items():
            sel = [n for n, i in enumerate(frames) if a <= i <= b]
            fsel = [frames[n] for n in sel]
            win[nm] = {g: {k: stats(np.asarray(v)[sel], fsel) for (gg, k), v in per.items() if gg == g}
                       for g in ("framing", "proportions", "shape")}
        rep = {"input": str(fr.path), "coverage": plans[label]["coverage"], "detection": rlog,
               "frontal_level_from": level_from.get(label), "summary": summ, "windows": win}
        if policy[label] in ("flat", "alpha"):
            rep["segmenter_on_render_vs_used_mask_iou"] = stats(
                [iou(foreground(R[i][0], "segmenter")[0], R[i][0]["mask"]) if R[i] else np.nan for i in frames])
        gt = dict(x.split("=", 1) for x in args.gt)
        if label in gt:
            ok = [i for i in frames if R[i] is not None]
            rep["detector_bias_vs_bones"] = calibrate({i: R[i][1:] for i in ok}, gt[label], ok)
        report["renders"][label] = rep
    ## noise floors: the reference render's per-frame repeatability (or an imported full run's)
    floors = {}
    for k in sum(KEYS.values(), []):
        if prior:
            floors[k] = prior.get("noise_floors", {}).get(k)
        else:
            floors[k] = noise_sd(err(k, pers[ref][k]) if k.startswith("iou") else pers[ref][k], frames)
    report["noise_floors"] = floors
    report["frontal_levels"] = levels
    report["frontal_level_from"] = {"source": level_from.get("source"), **{l: level_from.get(l) for l in labels}}
    report["noise_floor_source"] = str(args.noise_floor) if args.noise_floor else f"reference '{ref}' in this run"
    report["reference_verdict"] = reference_verdict(ref, pers[ref], frames, windows)
    for label in labels:
        if label != ref:
            report["verdicts"][label] = verdict(label, pers[label], pers[ref], frames, floors, windows, ref)
    write_sheet(args.out / "sheet.jpg", [sheet[i] for i in sheet_frames])
    (args.out / "summary.json").write_text(json.dumps(clean(report), indent=1) + "\n")
    with open(args.out / "per_frame.tsv", "w") as f:
        f.writelines("\t".join(map(str, r)) + "\n" for r in tsv)
    with open(args.out / "frame_info.tsv", "w") as f:
        f.writelines("\t".join(map(str, r)) + "\n" for r in info)
    with open(args.out / "verdicts.txt", "w") as f:
        f.writelines(l + "\n" for v in [report["reference_verdict"], *report["verdicts"].values()] for l in v["lines"])
    print_table(report)


def fmt(v):
    return "" if v is None or not np.isfinite(v) else f"{v:.5g}"


def print_table(report):
    rows = [("framing", "face_size"), ("framing", "head_y"), ("framing", "shoulder_y"), ("framing", "torso_y"),
            ("proportions", "sil_sw_over_face"), ("proportions", "neck_chin_over_face"),
            ("proportions", "shoulder_slope_l_deg"), ("proportions", "shoulder_slope_r_deg"),
            ("proportions", "sil_sw_over_waist_sil"), ("proportions", "sil_sw_over_hip_sil"),
            ("shape", "iou_raw"), ("shape", "iou_aligned"), ("shape", "iou_aligned_torso")]
    print("median delta (n/of)".ljust(28) + "".join(l[:20].rjust(22) for l in report["renders"]))
    for g, k in rows:
        cells = []
        for rep in report["renders"].values():
            s = rep["summary"][g].get(k, {})
            cells.append(f"{s['median']:+.3f} ({s['n']}/{s['of']})" if s.get("median") is not None else f"- (0/{s.get('of')})")
        print(f"{g[:4]}.{k}"[:28].ljust(28) + "".join(c.rjust(22) for c in cells))
    for v in [report["reference_verdict"], *report["verdicts"].values()]:
        for line in v["lines"]:
            print(line)


if __name__ == "__main__":
    main()
