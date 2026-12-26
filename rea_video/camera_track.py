"""How the camera moved inside a shot, measured: which way, from when to when, by how much, and where it cannot be told.

One number per shot loses a move that starts late, turns back or changes kind, and a single fit over all corners
follows whatever has the most texture, often the person. So the shot is read a dozen times a second: corners are
taken evenly from every part of the frame, grouped by the motion they share, and the group that spans the frame (not
the one with the most corners) is taken as the background. When no group does, that stretch is ``unknown``, never
"static".

What one lens cannot tell stays open: turning the camera and sliding it give the same name here, and so do moving in
and zooming in. A reader that watches the clip (camera.py) can say which.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .i18n import LangDict, T

RATE = 12.0              # readings a second
GRID = 6                 # corners are taken evenly from GRID x GRID cells
PER_CELL = 8
FIT_PX = 0.0025          # a corner belongs to a motion when it lands this close (share of the frame's long side)
MIN_POINTS = 12
MIN_CELLS = 5
MIN_SPAN = 0.35          # the background's corners reach across this share of the width or the height
CLEAR = 1.25             # and cover this much more of the frame than a group moving differently
WINDOW = 0.4             # seconds a rate is smoothed over
GAP = 0.3                # an unreadable stretch shorter than this is bridged
LONG = 4                 # a slow move is a fraction of a pixel from one reading to the next: read it again over this many
SLOW = 0.03              # and take that reading while it moves less than this
SHORTEST = 0.25          # seconds; shorter pieces join their neighbour
# a move is one that is fast enough to see and adds up to something: (rate per second, total); frame shares for
# side / vertical, log scale for size, degrees for roll
LIMITS = {"x": (0.02, 0.015), "y": (0.02, 0.015), "zoom": (0.01, 0.02), "roll": (2.0, 2.0)}
# a hand drifts out and comes back: a move this brief and small, next to one the other way, is the hand
SWAY_S, SWAY = 1.0, {"x": 0.04, "y": 0.04, "zoom": 0.04, "roll": 4.0}
# turning a wide lens stretches the picture: size and roll count as moves only beyond this share of the sideways travel
LEAK = {"zoom": 0.15, "roll": 10.0}
NAMES = {("x", 1): "left", ("x", -1): "right", ("y", 1): "up", ("y", -1): "down",
         ("zoom", 1): "in", ("zoom", -1): "out", ("roll", 1): "roll_ccw", ("roll", -1): "roll_cw"}
MOVE = LangDict({"left": "左摇/左移", "right": "右摇/右移", "up": "上摇/上升", "down": "下摇/下降", "in": "推近/放大", "out": "拉远/缩小",
                 "roll_cw": "顺时针滚转", "roll_ccw": "逆时针滚转", "static": "固定", "unknown": "看不出"},
                en={"left": "pan / truck left", "right": "pan / truck right", "up": "tilt / rise up", "down": "tilt / lower down",
                    "in": "push / zoom in", "out": "pull / zoom out", "roll_cw": "roll clockwise",
                    "roll_ccw": "roll counter-clockwise", "static": "static", "unknown": "cannot tell"})


def _corners(gray: np.ndarray) -> np.ndarray:
    """Corners from every cell of the frame, so a richly textured subject cannot outnumber the background."""
    h, w = gray.shape
    score = cv2.cornerMinEigenVal(gray, 5)
    peak = (score == cv2.dilate(score, np.ones((7, 7)))) & (score > 2e-5)
    peak[:4], peak[-4:], peak[:, :4], peak[:, -4:] = False, False, False, False
    ys, xs = np.nonzero(peak)
    if not len(xs):
        return np.zeros((0, 2), np.float32)
    cell = (ys * GRID // h) * GRID + xs * GRID // w
    order = np.lexsort((-score[ys, xs], cell))
    first = np.r_[0, np.flatnonzero(np.diff(cell[order])) + 1]
    rank = np.arange(len(order)) - np.repeat(first, np.diff(np.r_[first, len(order)]))
    keep = order[rank < PER_CELL]
    return np.stack([xs[keep], ys[keep]], 1).astype(np.float32)


def _follow(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = _corners(a)
    if len(p) < MIN_POINTS:
        return p[:0], p[:0]
    q, s1, _ = cv2.calcOpticalFlowPyrLK(a, b, p[:, None], None, winSize=(21, 21), maxLevel=4)
    r, s2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, winSize=(21, 21), maxLevel=4)
    ok = (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm(p - r[:, 0], axis=1) < 1.0)
    return p[ok], q[ok, 0]


def _spread(p: np.ndarray, member: np.ndarray, size: tuple[int, int]) -> tuple[float, int, float]:
    """How much of the frame a group covers. Cells at the frame's edge count double: a subject stands in the middle,
    the background runs out of the picture. A cell counts by the share of its corners in the group, so a caption
    over a moving background gives its cells away."""
    w, h = size
    cell = np.minimum(p[:, 1] * GRID // h, GRID - 1).astype(int) * GRID + np.minimum(p[:, 0] * GRID // w, GRID - 1).astype(int)
    total = np.bincount(cell, minlength=GRID * GRID)
    mine = np.bincount(cell[member], minlength=GRID * GRID)
    share = mine / np.maximum(total, 1)
    share[mine < 2] = 0
    row, col = np.divmod(np.arange(GRID * GRID), GRID)
    edge = (row == 0) | (row == GRID - 1) | (col == 0) | (col == GRID - 1)
    span = float(max(np.ptp(p[member, 0]) / w, np.ptp(p[member, 1]) / h)) if member.any() else 0.0
    return float((share * np.where(edge, 2.0, 1.0)).sum()), int((share >= 0.25).sum()), span


def read_step(a: np.ndarray, b: np.ndarray) -> np.ndarray | str:
    """The background's motion between two gray pictures: x, y (frame shares, the picture's own drift), zoom (log
    scale), roll (degrees), all about the frame's centre. "lost" when too little could be followed, "rival" when two motions
    cover the frame about equally and neither is surely the background's."""
    h, w = a.shape
    p, q = _follow(a, b)
    if len(p) < MIN_POINTS:
        return "lost"
    tol = max(0.8, FIT_PX * max(w, h))
    centre = np.float32([w / 2, h / 2])
    left = np.ones(len(p), bool)
    groups = []
    still = np.linalg.norm(q - p, axis=1) < 0.35
    if still.sum() >= MIN_POINTS:
        groups.append((still, np.float64([[1, 0, 0], [0, 1, 0]])))
    for _ in range(3):
        if left.sum() < MIN_POINTS:
            break
        m, inl = cv2.estimateAffinePartial2D(p[left], q[left], method=cv2.RANSAC, ransacReprojThreshold=tol, maxIters=500)
        if m is None:
            break
        fits = np.linalg.norm(p @ m[:, :2].T + m[:, 2] - q, axis=1) < tol
        if fits.sum() < MIN_POINTS:
            break
        groups.append((fits, m))
        left &= ~fits
    ranked = sorted(((*_spread(p, g, (w, h)), g, m) for g, m in groups), key=lambda r: -r[0])
    if not ranked:
        return "lost"
    cover, cells, span, member, m = ranked[0]
    if cells < MIN_CELLS or span < MIN_SPAN:
        return "lost"

    for other in ranked[1:]:
        q1, q2 = (p[other[3]] @ o[:, :2].T + o[:, 2] for o in (m, other[4]))
        if np.median(np.linalg.norm(q1 - q2, axis=1)) > 2 * tol and other[0] * CLEAR > cover:
            return "rival"
    dx, dy = centre @ m[:, :2].T + m[:, 2] - centre
    return np.array([dx / w, dy / h, math.log(max(1e-6, math.hypot(m[0, 0], m[1, 0]))), -math.degrees(math.atan2(m[1, 0], m[0, 0]))])


class Track:
    """Fed a shot's frames in order; keeps about RATE readings a second."""

    def __init__(self) -> None:
        self.prev: np.ndarray | None = None
        self.far: np.ndarray | None = None  # the picture LONG readings ago
        self.t_prev = 0.0
        self.steps: list[tuple[float, float, np.ndarray | None]] = []

    def add(self, t: float, gray: np.ndarray) -> None:
        if self.prev is None:
            self.prev = self.far = gray
            self.t_prev = t
            return
        if t - self.t_prev < 1.0 / RATE - 1e-3:
            return
        got = read_step(self.prev, gray)
        self.steps.append((self.t_prev, t, None if isinstance(got, str) else got))
        self.prev, self.t_prev = gray, t
        if len(self.steps) % LONG == 0:
            self._slow(gray)
            self.far = gray

    def _slow(self, gray: np.ndarray) -> None:
        last = self.steps[-LONG:]
        if any(v is not None and np.abs(v[:2]).max() > SLOW / LONG for _, _, v in last):
            return
        got = read_step(self.far, gray)
        if isinstance(got, str):
            if got == "rival":  # seen from further apart, two things move differently: "still" was not a finding
                self.steps[-LONG:] = [(a, b, None) for a, b, _ in last]
            return
        whole = last[-1][1] - last[0][0]
        self.steps[-LONG:] = [(a, b, got * (b - a) / whole) for a, b, _ in last]


def _runs(keys: list) -> list[list[int]]:
    out: list[list[int]] = []
    for i, k in enumerate(keys):
        if out and keys[out[-1][0]] == k:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return out


def _smooth(rate: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """A median drops one wild reading, a mean evens out the rest (frames repeated by a rate change read as stops)."""
    k = max(1, int(round(WINDOW / max(1e-3, float(np.median(dt))) / 2)))
    pad = np.pad(rate, ((k, k), (0, 0)), mode="edge")
    med = np.array([np.median(pad[max(0, i + k - 1):i + k + 2], axis=0) for i in range(len(rate))])
    pad = np.pad(med, ((k, k), (0, 0)), mode="edge")
    return np.array([pad[i:i + 2 * k + 1].mean(axis=0) for i in range(len(rate))])


def summarize(steps: list[tuple[float, float, np.ndarray | None]]) -> dict | None:
    """Timed pieces of the camera's path. None for a shot too short to read."""
    if len(steps) < 3:
        return None
    a, b = np.array([s[0] for s in steps]), np.array([s[1] for s in steps])
    dt = np.maximum(b - a, 1e-3)
    known = np.array([s[2] is not None for s in steps])
    for i, j in _runs(known.tolist()):
        if not known[i] and b[j - 1] - a[i] <= GAP and i > 0 and j < len(steps):
            known[i:j] = True  # bridged: rates come from both sides
    read = np.array([s[2] is not None for s in steps])
    v = np.array([s[2] if s[2] is not None else np.zeros(4) for s in steps])
    rate = v / dt[:, None]
    axes = list(LIMITS)
    signs = np.zeros((len(steps), 4), int)
    shake = []
    for i, j in _runs(known.tolist()):
        if not known[i]:
            continue
        idx = np.arange(i, j)
        good = idx[read[i:j]]
        if not len(good):
            known[i:j] = False
            continue
        r = np.stack([np.interp(idx, good, rate[good, c]) for c in range(4)], 1)
        s = _smooth(r, dt[i:j])
        path, even = np.cumsum(r * dt[i:j, None], 0), np.cumsum(s * dt[i:j, None], 0)
        shake.append((path - even)[:, :2])
        rate[i:j] = r
        for c, ax in enumerate(axes):
            fast, far = LIMITS[ax]
            sg = np.where(np.abs(s[:, c]) >= fast, np.sign(s[:, c]), 0).astype(int)
            net = {(p, q): (r[p:q] * dt[i + p:i + q, None]).sum(0) for p, q in _runs(sg.tolist()) if sg[p]}
            for (p, q), n in net.items():
                if abs(n[c]) < max(far, LEAK.get(ax, 0.0) * np.abs(n[:2]).max()):
                    sg[p:q] = 0
            left = [(p, q) for p, q in net if sg[p]]
            for (p, q), before, after in zip(left, [None, *left[:-1]], [*left[1:], None]):
                back = [o for o in (before, after) if o and net[o][c] * net[p, q][c] < 0
                        and dt[i + min(q, o[1]):i + max(p, o[0])].sum() < SWAY_S / 2]
                if back and dt[i + p:i + q].sum() < SWAY_S and abs(net[p, q][c]) < SWAY[ax]:
                    sg[p:q] = 0
            signs[i:j, c] = sg
    keys = [tuple(signs[i]) if known[i] else None for i in range(len(steps))]
    while True:  # pieces too short to be a move of their own join the longer neighbour
        runs = _runs(keys)
        short = [(b[j - 1] - a[i], n) for n, (i, j) in enumerate(runs) if b[j - 1] - a[i] < SHORTEST]
        if not short or len(runs) == 1:
            break
        n = min(short)[1]
        near = [m for m in (n - 1, n + 1) if 0 <= m < len(runs)]
        to = max(near, key=lambda m: b[runs[m][1] - 1] - a[runs[m][0]])
        i, j = runs[n]
        keys[i:j] = [keys[runs[to][0]]] * (j - i)
    out = []
    for i, j in runs:
        seg = {"start": round(float(a[i]), 3), "end": round(float(b[j - 1]), 3)}
        if keys[i] is None:
            out.append({**seg, "moves": ["unknown"]})
            continue
        net = (rate[i:j] * dt[i:j, None])[known[i:j]].sum(0)
        moves = [NAMES[ax, k] for ax, k in zip(axes, keys[i]) if k]
        out.append({**seg, "moves": moves or ["static"], "shift_x_pct": round(100 * float(net[0]), 1), "shift_y_pct": round(100 * float(net[1]), 1),
                    "scale": round(math.exp(float(net[2])), 3), "roll_deg": round(float(net[3]), 1)})
    jitter = np.concatenate(shake) if shake else np.zeros((1, 2))
    return {"segments": out, "unknown_share": round(float((dt * ~known).sum() / dt.sum()), 3),
            "shake_pct": round(100 * float(np.sqrt((jitter ** 2).sum(1).mean())), 3)}


def words(seg: dict) -> str:
    return T("+", " + ").join(MOVE.get(m, m) for m in seg["moves"])


def path_line(path: dict | None, start: float = 0.0) -> str:
    """The path in one line, seconds from the shot's start: "0.0-1.2s 固定；1.2-3.0s 推近/放大（1.31 倍）"."""
    if not path:
        return ""
    bits = []
    for s in path["segments"]:
        size = T("（{k:.2f} 倍）", " ({k:.2f}x)", k=s["scale"]) if {"in", "out"} & set(s["moves"]) else ""
        bits.append(f"{s['start'] - start:.1f}-{s['end'] - start:.1f}s {words(s)}{size}")
    return T("；", "; ").join(bits)


def main_move(path: dict | None) -> str | None:
    """The move that fills most of the readable time, "static" when nothing moved, None when it cannot be told."""
    if not path or path["unknown_share"] > 0.5:
        return None
    held: dict[str, float] = {}
    for s in path["segments"]:
        if s["moves"] != ["unknown"]:
            for m in s["moves"]:
                held[m] = held.get(m, 0.0) + s["end"] - s["start"]
    moving = {m: t for m, t in held.items() if m != "static"}
    if moving and max(moving.values()) >= 0.25 * sum(s["end"] - s["start"] for s in path["segments"]):
        return max(moving, key=moving.get)
    return "static" if held else None


TRAJ = {"left": "pan_left", "right": "pan_right", "up": "tilt_up", "down": "tilt_down", "in": "push_in", "out": "pull_out", "static": "static"}


def facts(feats: dict) -> dict:
    """The shot's camera facts for whoever words or remakes the move: ``camera_traj`` and ``net_zoom_pct`` from the
    timed path when it was measured (``camera_traj`` None = cannot be told), else the whole-shot values."""
    path = feats.get("camera_track")
    if not path:
        return {k: feats.get(k) for k in ("camera_traj", "net_zoom_pct")}
    move = main_move(path)
    traj = TRAJ.get(move) if move else None
    if traj == "static" and feats.get("camera") == "handheld_like":
        traj = "handheld"
    zoom = math.prod(s.get("scale", 1.0) for s in path["segments"])
    return {"camera_traj": traj, "net_zoom_pct": round(100 * (zoom - 1), 1),
            "camera_path": path_line(path, path["segments"][0]["start"])}


def brief(feats: dict) -> str:
    """The moves in order, for a table cell; "" when the path was not measured."""
    path = feats.get("camera_track")
    if not path:
        return ""
    said: list[str] = []
    for s in path["segments"]:
        w = words(s)
        if not said or said[-1] != w:
            said.append(w)
    return " → ".join(said[:4]) + (" → …" if len(said) > 4 else "")
