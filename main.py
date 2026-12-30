# PlanarPush | one cell | CPU | rerun to resume
MODE = "full"         # full, smoke, history, validation, engineering
USE_DRIVE = True     # True keeps checkpoints after a Colab runtime reset
WORKERS = 2           # CPU worker processes

import os, sys, subprocess, tempfile, json, zipfile
from pathlib import Path
root=Path(tempfile.mkdtemp(prefix='planarpush_'))
try:
    from google.colab import drive
except ImportError:
    drive=None
if USE_DRIVE and drive is not None:
    drive.mount('/content/drive')
    work=Path('/content/drive/MyDrive/PlanarPush_v2_runs')
else:
    work=Path.cwd()/'PlanarPush_v2_runs'
work.mkdir(exist_ok=True,parents=True)
print('PlanarPush | CPU |',MODE,'| checkpoints and outputs:',work,flush=True)

# Complete simulator, planners, paired analysis and checks
SOURCE = r'''"""Closed-loop planar pushing test. SI units in MuJoCo, mm and degrees in logs."""

from importlib.metadata import version
import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
import os
import platform
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import mujoco as mj  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
SHAPES = [(45, 45), (45, 60), (60, 40), (35, 65), (70, 35)]
H = 6
TOL = 2.0
MUS = np.array([0.12, 0.25, 0.4, 0.55, 0.72])
BASE_NOISE = np.array([0.18, 0.18, 0.20])
# Effective likelihood width includes allowance for model mismatch.
WIDTH = np.array([0.52, 0.52, 0.55])
PRIOR = np.full(len(MUS), 1 / len(MUS))
ACTIONS = list(
    itertools.product(range(4), [-0.6, 0.0, 0.6], [-0.50, 0.0, 0.50], [3.0, 7.0, 11.0])
)
VERSION = "2.0.0"
TYPES = ("nominal", "fixed_prior", "latest_only", "adaptive", "lookahead", "dual")
MARGINS = tuple(
    m + suffix for m in ("adaptive", "lookahead", "dual") for suffix in ("", "_margin")
)
RULES = ("fixed_200", "fixed_150", "fixed_125", "scale_only", "scale_shape")
SCALES = (0.5, 1.0, 2.0)
HISTORY = [
    ("planning_A", 314159, (1.0,), TYPES),
    ("planning_B", 271828, (1.0,), TYPES),
    ("margin", 161803, (1.0,), MARGINS),
    ("stress", 577215, SCALES, MARGINS),
    ("thresholds", 731029, SCALES, RULES),
]
CONFIRM = ("validation", 926537, SCALES, RULES)


def expand(mode):
    n = 100
    if mode == "smoke":
        blocks = [
            ("smoke_plans", 6103, (1.0,), TYPES),
            ("smoke_margin", 6104, SCALES, MARGINS),
            ("smoke_rules", 6105, SCALES, RULES),
        ]
        n = 2
    elif mode == "history":
        blocks = HISTORY
    elif mode == "validation":
        blocks = [CONFIRM]
    elif mode == "engineering":
        blocks = HISTORY + [("engineering", 816438, SCALES, RULES)]
    elif mode == "full":
        blocks = HISTORY + [CONFIRM]
    else:
        raise ValueError(mode)
    return [(b, seed, scale, names) for b, seed, scales, names in blocks for scale in scales], n


def threshold(label, r2, scale):
    if label in RULES:
        if label.startswith("fixed_"):
            return int(label.split("_")[1]) / 100.0
        if label == "scale_only":
            return max(0.0, TOL - 0.5 * scale)
        sigma = scale * BASE_NOISE
        return max(0.0, TOL - 1.96 * max(sigma[0], math.sqrt(r2) * np.deg2rad(sigma[2])))
    return 1.5 if label.endswith("_margin") else TOL


def planner(label):
    return "lookahead" if label in RULES else label.removesuffix("_margin")


XML = """
<mujoco>
  <option timestep="{dt}" cone="elliptic" tolerance="1e-10" iterations="60"/>
  <default><geom solref="0.005 1" solimp="0.95 0.99 0.0001" condim="3"/></default>
  <worldbody>
    <geom type="plane" size="1 1 .01" priority="1" friction="{floor}"/>
    <body pos="0 0 0.010">
      <freejoint/>
      <geom type="box" size="{hx} {hy} .010" mass="{mass}"/>
    </body>
    <body pos="0 0 .010">
      <joint type="slide" axis="1 0 0"/>
      <joint type="slide" axis="0 1 0"/>
      <geom type="cylinder" size=".005 .008" mass="10" priority="2" friction="{mu}"/>
    </body>
  </worldbody>
</mujoco>"""


def model_for(s, mu, floor, mass):
    hx, hy = np.array(SHAPES[s]) / 1000
    return mj.MjModel.from_xml_string(
        XML.format(hx=hx, hy=hy, mu=mu, floor=floor, mass=mass, dt=0.001)
    )


def new_episode(model):
    d = mj.MjData(model)
    d.qpos[7:9] = [0.5, 0.5]
    mj.mj_step(model, d, nstep=100)
    return d


def pose(d):
    w, x, y, z = d.qpos[3:7]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([1000 * d.qpos[0], 1000 * d.qpos[1], np.degrees(yaw)])


def rotate(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def path_for(s, obs, aid):
    face, offset, angle, length = ACTIONS[aid]
    normal = rotate(obs[2] + 90 * face)
    hx, hy = SHAPES[s] if face % 2 == 0 else SHAPES[s][::-1]
    touch = obs[:2] + normal @ [-hx - 5, offset * hy]
    direction = normal @ [np.cos(angle), np.sin(angle)]
    # Prescribed tool at 25 mm/s. Start 2 mm before predicted contact.
    n = round((2 + length) * 40)
    end = touch + length * direction
    withdraw = -normal[:, 0]
    route = np.vstack(
        [
            touch + np.arange(-80, n - 80)[:, None] * 0.025 * direction,
            end + np.arange(120)[:, None] * 0.025 * withdraw,
        ]
    )
    return route, n, direction, withdraw


def start_gap(s, q0, route):
    gap = np.abs(rotate(-q0[2]) @ (route[0] - q0[:2])) - np.array(SHAPES[s])
    clearance = float(np.linalg.norm(np.maximum(gap, 0.0)) + min(float(gap.max()), 0.0) - 5.0)
    return clearance


def push(model, d, s, obs, aid, capture=None):
    # The block and clock persist. Only the tip is relocated between strokes.
    route, n, direction, withdraw = path_for(s, obs, aid)
    clearance = start_gap(s, pose(d), route)
    for i, xy in enumerate(route):
        d.qpos[7:9] = xy * 0.001
        d.qvel[6:8] = 0.025 * (direction if i < n else withdraw)
        mj.mj_step(model, d)
        if capture is not None and i == n - 1:
            capture.append((float(d.time), d.qpos.copy()))
    # Ideal lift and transfer out of contact. Pusher dynamics are not part of the arm.
    d.qpos[7:9] = [0.5, 0.5]
    d.qvel[6:8] = 0
    mj.mj_step(model, d, nstep=75)
    if not np.isfinite(d.qpos).all() or any(w.number for w in d.warning):
        raise RuntimeError("Bad state")
    if abs(d.qpos[2] - 0.010) > 0.001:
        raise RuntimeError("Out-of-plane motion")
    return pose(d), clearance


def relative(before, after):
    u = after - before
    u[:2] = rotate(-before[2]) @ u[:2]
    u[2] = (u[2] + 180) % 360 - 180
    return u


def world(q, changes):
    t = np.deg2rad(q[..., 2])
    c = np.cos(t)[..., None, None]
    sn = np.sin(t)[..., None, None]
    x, y, a = np.moveaxis(changes, -1, 0)
    return np.stack(
        [
            q[..., 0, None, None] + c * x - sn * y,
            q[..., 1, None, None] + sn * x + c * y,
            q[..., 2, None, None] + a,
        ],
        axis=-1,
    )


def loss(q, g, r2):
    e = q - g
    return np.sqrt(
        e[..., 0] ** 2 + e[..., 1] ** 2 + 4 * r2 * np.sin(np.deg2rad(e[..., 2]) / 2) ** 2
    )


def update(prior, y, means):
    ll = -0.5 * np.sum(((y[..., None, :] - means) / WIDTH) ** 2, axis=-1) + np.log(
        np.maximum(prior, 1e-14)
    )
    w = np.exp(ll - ll.max(axis=-1, keepdims=True))
    return w / w.sum(axis=-1, keepdims=True)


def plan(name, q, g, r2, bank, w, left, stop_mm):
    # Each row is a hypothesis and each column an available action.
    pred = world(q, bank)
    one = w @ loss(pred, g, r2)
    now = float(loss(q, g, r2))
    best = int(one.argmin())
    # Only the immediate observed stop check changes. Both forecasts retain the 2 mm goal.
    if now <= stop_mm:
        return -1
    if name not in ("dual", "lookahead") or left == 1:
        return best if one[best] < now else -1
    # Matched two-step policies. Both use a 12-action shortlist, the same
    # hypothetical observations and a stop option at the second decision.
    # Only dual forecasts the friction belief update before choosing the second push.
    ids = np.argsort(one, kind="stable")[:12]
    qs = pred[:, ids, :].transpose(1, 0, 2)
    flat = qs.reshape(-1, 3)
    later = loss(world(flat, bank), g, r2)
    if name == "dual":
        z = bank[:, ids, :].transpose(1, 0, 2)
        weights = update(w, z, z[:, None, :, :]).reshape(-1, len(w))
    else:
        weights = np.broadcast_to(w, (len(flat), len(w)))
    next_min = np.einsum("ij,ijk->ik", weights, later).min(axis=1)
    held = loss(flat, g, r2)
    second = np.where(held <= TOL, held, np.minimum(held, next_min)).reshape(len(ids), len(w))
    score = 0.12 * one[ids] + 0.88 * (second @ w)
    k = int(score.argmin())
    return int(ids[k]) if score[k] < now else -1


def scenario(seed, s, i, scale):
    rng = np.random.default_rng([seed, s, i, 1])
    # Independent targets, not sampled from the model predictions.
    goal = np.array([rng.uniform(19, 32), rng.uniform(-14, 14), rng.uniform(-14, 14)])
    mu, floor, mass = (
        rng.uniform(0.08, 0.85),
        rng.uniform(0.22, 0.38),
        rng.uniform(0.4, 0.6),
    )
    return goal, mu, floor, mass, rng.normal(size=(H + 1, 3)) * (scale * BASE_NOISE)


def case(s, i, seed, scale, names, bank):
    g, mu, floor, mass, noise = scenario(seed, s, i, scale)
    model = model_for(s, mu, floor, mass)
    r2 = sum(z * z for z in SHAPES[s])
    episodes = []
    steps = []
    for label in names:
        name = planner(label)
        limit = threshold(label, r2, scale)
        d = new_episode(model)
        obs = pose(d) + noise[0]
        w = PRIOR.copy() if name != "nominal" else np.eye(len(MUS))[2]
        trace = []
        stop = "budget"
        for k in range(H):
            before = pose(d)
            tic = float(d.time)
            aid = plan(name, obs, g, r2, bank, w, H - k, limit)
            if aid < 0:
                stop = "observed_tolerance" if loss(obs, g, r2) <= limit else "no_predicted_gain"
                break
            after, clearance = push(model, d, s, obs, aid)
            next_obs = after + noise[k + 1]
            old = w.copy()
            if name not in ("fixed_prior", "nominal"):
                w = update(
                    PRIOR if name == "latest_only" else old,
                    relative(obs, next_obs),
                    bank[:, aid],
                )
            trace.append(
                [
                    s,
                    i,
                    label,
                    k + 1,
                    tic,
                    float(d.time),
                    aid,
                    *ACTIONS[aid],
                    *before,
                    *after,
                    *obs,
                    *next_obs,
                    old @ MUS,
                    w @ MUS,
                    *w,
                    float(loss(after, g, r2)),
                    clearance,
                ]
            )
            obs = next_obs
        final = pose(d)
        err = float(loss(final, g, r2))
        episodes.append(
            [
                s,
                i,
                label,
                mu,
                floor,
                mass,
                *g,
                *final,
                len(trace),
                stop,
                err,
                int(err <= TOL),
                float(w @ MUS),
                limit,
                float(loss(obs, g, r2)),
                float(d.time),
            ]
        )
        steps.extend(trace)
    return episodes, steps


EPI = "shape_id case_id method true_tool_mu table_mu mass_kg goal_x goal_y goal_deg final_x final_y final_deg pushes stop error_mm success estimated_mu stop_threshold_mm observed_error_mm end_s".split()
STEP = "shape_id case_id method step start_s end_s action face offset_fraction inclination_rad length_mm x0 y0 yaw0 x1 y1 yaw1 obs_x0 obs_y0 obs_yaw0 obs_x1 obs_y1 obs_yaw1 mu_before mu_after p012 p025 p040 p055 p072 error_mm start_clearance_mm".split()
LIB = "shape_id hypothesis_mu action face offset_fraction inclination_rad length_mm dx_mm dy_mm dyaw_deg".split()


def require(flag, reason):
    if not flag:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def store(path, obj):
    content = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(
        gzip.compress(digest(content).encode() + b"\n" + content, compresslevel=2, mtime=0)
    )
    tmp.replace(path)


def load(path):
    sig, content = gzip.decompress(path.read_bytes()).split(b"\n", 1)
    require(digest(content) == sig.decode(), "Checkpoint checksum mismatch")
    return json.loads(content)


def intact(path):
    if not path.is_file():
        return False
    try:
        load(path)
        return True
    except (ValueError, EOFError, OSError, UnicodeError):
        return False


def bank_job(job):
    path, s, h = job
    model = model_for(s, MUS[h], 0.30, 0.50)
    rows = []
    for aid in range(len(ACTIONS)):
        d = new_episode(model)
        q = pose(d)
        end, clearance = push(model, d, s, q, aid)
        require(clearance > 0, "Overlapping tool in action bank")
        rows.append(relative(q, end).tolist())
    store(path, rows)


@lru_cache(maxsize=6)
def read_bank(cache, s):
    a = np.array([load(cache / f"bank_{s}_{h}.gz") for h in range(len(MUS))])
    require(
        a.shape == (len(MUS), len(ACTIONS), 3) and np.isfinite(a).all(),
        "Invalid action bank",
    )
    return a


def batch_job(job):
    path, seed, scale, names, s, indices = job
    bank = read_bank(path.parent, s)
    store(path, [case(s, i, seed, scale, names, bank) for i in indices])


def batches(cache, spec, n):
    block, seed, scale, names = spec
    for s in range(3):
        for start in range(0, n, 5):
            indices = range(start, min(start + 5, n))
            path = cache / f"{block}_{seed}_{scale:g}_{s}_{start}_{len(indices)}.gz"
            yield path, seed, scale, names, s, indices


def run_group(pool, func, jobs, label):
    todo = [j for j in jobs if not intact(j[0])]
    total = len(jobs)
    offset = total - len(todo)
    print(f"{label} | {offset}/{total} checkpoints valid", flush=True)
    if not todo:
        return
    start = time.perf_counter()
    futures = [pool.submit(func, j) for j in todo]
    try:
        for n, task in enumerate(as_completed(futures), 1):
            task.result()
            if n == 1 or n % 10 == 0 or n == len(todo):
                elapsed = time.perf_counter() - start
                print(
                    f"{label} | {offset + n}/{total} batches | {(n + offset) / total:.1%} | block ETA {elapsed * (len(todo) - n) / n:.0f}s",
                    flush=True,
                )
    except BaseException:
        for task in futures:
            task.cancel()
        raise


def simulate(cache, mode, workers):
    specs, n = expand(mode)
    cache.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        run_group(
            pool,
            bank_job,
            [(cache / f"bank_{s}_{h}.gz", s, h) for s in range(3) for h in range(5)],
            "Bank",
        )
        for q, spec in enumerate(specs, 1):
            run_group(
                pool,
                batch_job,
                list(batches(cache, spec, n)),
                f"{q}/{len(specs)} {spec[0]} noise {spec[2]:g}x",
            )


def contrasts(names):
    if names == TYPES:
        return [
            ("adaptive", "fixed_prior"),
            ("adaptive", "latest_only"),
            ("lookahead", "adaptive"),
            ("dual", "lookahead"),
        ]
    if names == MARGINS:
        return [(m + "_margin", m) for m in ("lookahead", "adaptive", "dual")] + [
            ("dual_margin", "lookahead_margin"),
            ("lookahead", "adaptive"),
            ("lookahead_margin", "adaptive_margin"),
        ]
    return [
        ("fixed_125", "fixed_150"),
        ("fixed_150", "fixed_200"),
        ("scale_shape", "fixed_125"),
        ("scale_shape", "fixed_150"),
        ("scale_shape", "scale_only"),
    ]


def mcnemar(won, lost):
    """Exact, two-sided conditional test over discordant pairs."""
    count = won + lost
    return min(1.0, 2 * sum(math.comb(count, k) for k in range(min(won, lost) + 1)) / 2**count)


def compare(u, v, boot):
    diff = u[:, 0] - v[:, 0]
    won = int((diff > 0).sum())
    lost = int((diff < 0).sum())
    record = dict(
        recovered=won,
        lost=lost,
        both_failed=int(((u[:, 0] + v[:, 0]) == 0).sum()),
        both_succeeded=int(((u[:, 0] + v[:, 0]) == 2).sum()),
        p_mcnemar=mcnemar(won, lost),
    )
    for j, field in enumerate(["failure_pp", "error_mm", "pushes"]):
        delta = (u[:, j] - v[:, j]) * (-100 if j == 0 else 1)
        record[field] = float(delta.mean())
        means = delta[boot].mean(axis=1)
        record[field + "_lo"], record[field + "_hi"] = np.percentile(means, [2.5, 97.5])
    return record


def corner_rms(q, g, s):
    """Independent check using explicit coordinates of all four labeled corners."""
    a, b = SHAPES[s]
    corners = (a + 1j * b, a - 1j * b, -a + 1j * b, -a - 1j * b)

    def place(p):
        ang = math.radians(p[2])
        return complex(p[0], p[1]), complex(math.cos(ang), math.sin(ang))

    x, r = place(q)
    y, u = place(g)
    return math.sqrt(sum(abs(x + r * c - y - u * c) ** 2 for c in corners) / 4)


def validate(records, spec, n):
    """Validate the complete paired panel, regenerated measurements and trajectory continuity."""
    block, seed, scale, names = spec
    require(len(records) == 3 * n, "Incomplete cases")
    rows = []
    steps = []
    for k, (episodes, trace) in enumerate(records):
        s, i = divmod(k, n)
        goal, mu, floor, mass, noise = scenario(seed, s, i, scale)
        require([e[2] for e in episodes] == list(names), "Incorrect policy panel")
        start = 0
        for e in episodes:
            label = e[2]
            require(
                e[:2] == [s, i] and e[3:9] == [mu, floor, mass, *goal],
                "Unmatched scenario",
            )
            count = e[12]
            require(1 <= count <= H, "Invalid push count")
            series = trace[start : start + count]
            start += count
            limit = threshold(label, sum(z * z for z in SHAPES[s]), scale)
            require(
                e[17] == limit and len(series) == count,
                "Invalid threshold or missing push",
            )
            for t, r in enumerate(series):
                require(
                    len(r) == len(STEP) and r[:4] == [s, i, label, t + 1] and r[5] > r[4],
                    "Invalid step",
                )
                require(r[7:11] == list(ACTIONS[r[6]]), "Action mismatch")
                if t:
                    prev = series[t - 1]
                    require(
                        prev[5] == r[4]
                        and prev[14:17] == r[11:14]
                        and prev[20:23] == r[17:20]
                        and prev[24] == r[23],
                        "State discontinuity",
                    )
                require(
                    all(
                        abs(r[11 + j] + noise[t, j] - r[17 + j]) < 1e-10
                        and abs(r[14 + j] + noise[t + 1, j] - r[20 + j]) < 1e-10
                        for j in range(3)
                    ),
                    "Noise mismatch",
                )
                require(
                    corner_rms(r[17:20], goal, s) > limit - 1e-10,
                    "Invalid continuation",
                )
                require(
                    abs(r[30] - corner_rms(r[14:17], goal, s)) < 1e-10,
                    "Corner error mismatch",
                )
                require(
                    min(r[25:30]) >= 0
                    and abs(sum(r[25:30]) - 1) < 1e-9
                    and abs(r[24] - sum(v * m for v, m in zip(r[25:30], MUS))) < 1e-9,
                    "Invalid belief",
                )
            last = series[-1]
            measured = corner_rms(last[20:23], goal, s)
            reason = (
                "budget"
                if count == H
                else ("observed_tolerance" if measured <= limit else "no_predicted_gain")
            )
            require(
                len(e) == len(EPI)
                and e[9:12] == last[14:17]
                and e[14] == last[30]
                and e[15] == int(e[14] <= TOL)
                and e[13] == reason
                and abs(e[18] - measured) < 1e-10
                and e[16] == last[24]
                and e[19] == last[5],
                "Incorrect endpoint",
            )
        require(start == len(trace), "Orphan step")
        rows.extend(episodes)
        steps.extend(trace)
    return rows, steps


def write_csv(path, fields, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("wb") as raw:
        binary = (
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=5)
            if path.suffix == ".gz"
            else raw
        )
        with io.TextIOWrapper(binary, encoding="utf-8", newline="") as stream:
            w = csv.writer(stream, lineterminator="\n")
            w.writerow(fields)
            w.writerows(rows)


def write_table(path, records):
    keys = list(records[0])
    write_csv(path, keys, ([r[k] for k in keys] for r in records))


def metrics(rows, name):
    values = np.array([[e[15], e[14], e[12]] for e in rows if e[2] == name])
    selected = [e for e in rows if e[2] == name]
    failed = [e for e in selected if not e[15]]
    m = dict(
        method=name,
        cases=len(values),
        failures=len(failed),
        success_rate=values[:, 0].mean(),
        mean_error_mm=values[:, 1].mean(),
        p95_error_mm=np.percentile(values[:, 1], 95),
        mean_pushes=values[:, 2].mean(),
        total_pushes=int(values[:, 2].sum()),
        failed_tolerance=sum(e[13] == "observed_tolerance" for e in failed),
        failed_budget=sum(e[13] == "budget" for e in failed),
        failed_no_gain=sum(e[13] == "no_predicted_gain" for e in failed),
    )
    return values, m


def charts(metrics, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    palette = ["#294667", "#007762", "#BE532F", "#6F4F9A", "#926711", "#2F7CA3"]
    for block in dict.fromkeys(r["block"] for r in metrics):
        group = [r for r in metrics if r["block"] == block]
        methods = list(dict.fromkeys(r["method"] for r in group))
        levels = sorted({r["noise_scale"] for r in group})
        fig, axes = plt.subplots(1, 3, figsize=(11, 4))
        for k, (ax, field, title) in enumerate(
            zip(
                axes,
                ["failures", "mean_error_mm", "mean_pushes"],
                [
                    "A    Failed episodes",
                    "B    Mean final error (mm)",
                    "C    Mean pushes per episode",
                ],
            )
        ):
            for i, name in enumerate(methods):
                v = [r[field] for r in group if r["method"] == name]
                if len(levels) > 1:
                    ax.plot(
                        range(len(levels)),
                        v,
                        marker=["o", "s", "^", "D", "v", "X"][i],
                        color=palette[i],
                        ls=["-", "--", "-.", ":", "-", "--"][i],
                        label=name,
                        ms=5,
                    )
                else:
                    ax.bar(i, v[0], label=name, color=palette[i])
            if len(levels) > 1:
                ax.set_xticks(range(len(levels)), [f"{d:g}×" for d in levels])
                ax.set_xlabel("Sensor noise")
            else:
                ax.set_xticks(range(len(methods)), [str(j + 1) for j in range(len(methods))])
            if k == 0:
                ax.set_ylim(bottom=0, top=max(1, ax.get_ylim()[1]))
                ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            ax.set_title(title, loc="left", fontweight="bold", color="#173756", fontsize=11)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce5eb")
        handles, labels = axes[0].get_legend_handles_labels()
        if len(levels) == 1:
            labels = [f"{j + 1}  {m}" for j, m in enumerate(labels)]
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
        fig.subplots_adjust(left=0.055, right=0.985, bottom=0.27, top=0.89, wspace=0.28)
        folder = out / "figures"
        folder.mkdir(exist_ok=True)
        fig.savefig(folder / (block + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(folder / (block + ".png"), dpi=240)
        plt.close(fig)


def benchmark(rows, steps, banks, group, meta):
    """Replay one call per decision, including early stops, after the workers exit."""
    calls = []
    j = 0
    for e in rows:
        s, i, label = e[:3]
        name = planner(label)
        w = PRIOR.copy() if name != "nominal" else np.eye(len(MUS))[2]
        g = np.array(e[6:9])
        r2 = sum(z * z for z in SHAPES[s])
        for k in range(min(H, e[12] + 1)):
            if k < e[12]:
                row = steps[j]
                j += 1
                obs, aid = row[17:20], row[6]
            else:
                obs, aid = steps[j - 1][20:23], -1
            args = (name, np.array(obs), g, r2, banks[s], w, H - k, e[17])
            calls.append(([s, i, label, k + 1, aid], args))
            if aid >= 0:
                w = np.array(row[25:30])
    require(j == len(steps), "Incomplete replay")
    rng = np.random.default_rng([meta["seed"], 717, int(meta["noise_scale"] * 10)])
    rng.shuffle(calls)
    warmed = {}
    for key, args in calls:
        if warmed.get(key[2], 0) < 5:
            plan(*args)
            warmed[key[2]] = warmed.get(key[2], 0) + 1
    data = []
    for key, args in calls:
        cpu = time.process_time_ns()
        start = time.perf_counter_ns()
        action = plan(*args)
        elapsed = time.perf_counter_ns() - start
        used = time.process_time_ns() - cpu
        require(action == key[-1], f"Replay mismatch at {key}")
        data.append([*key, elapsed, used])
    write_csv(
        group / "decisions.csv.gz",
        "shape_id case_id method decision action wall_ns cpu_ns".split(),
        data,
    )
    summary = []
    for label in dict.fromkeys(e[2] for e in rows):
        subset = [r for r in data if r[2] == label]
        totals = {}
        for s, i, _, _, _, wall, cpu in subset:
            totals[s, i] = totals.get((s, i), 0) + wall
        wall, cpu = np.array([r[-2:] for r in subset]).T / 1e6
        moves = [r[-2] / 1e6 for r in subset if r[4] >= 0]
        summary.append(
            dict(
                **meta,
                method=label,
                episodes=len(totals),
                calls=len(subset),
                pushes=len(moves),
                stop_calls=len(subset) - len(moves),
                wall_mean_ms=np.mean(wall),
                wall_median_ms=np.median(wall),
                wall_p95_ms=np.percentile(wall, 95),
                wall_p99_ms=np.percentile(wall, 99),
                cpu_mean_ms=np.mean(cpu),
                cpu_median_ms=np.median(cpu),
                cpu_p95_ms=np.percentile(cpu, 95),
                push_only_wall_median_ms=np.median(moves),
                episode_wall_mean_ms=np.mean(list(totals.values())) / 1e6,
            )
        )
    return summary


def timing_chart(stats, out):
    import matplotlib.pyplot as plt

    first = stats[0]
    data = [
        r
        for r in stats
        if (r["block"], r["noise_scale"]) == (first["block"], first["noise_scale"])
    ]
    y = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(7, 3.3), layout="constrained")
    for field, color, offset, label in [
        ("wall_median_ms", "#126a75", -0.17, "Median"),
        ("wall_p95_ms", "#e09b4b", 0.17, "95th percentile"),
    ]:
        vals = [r[field] for r in data]
        ax.bar_label(
            ax.barh(y + offset, vals, height=0.31, color=color, label=label),
            fmt="%.3f",
            padding=4,
            fontsize=8,
        )
    ax.set_yticks(y, [r["method"].replace("_", " ").capitalize() for r in data])
    ax.invert_yaxis()
    ax.set_xlim(0, ax.get_xlim()[1] * 1.17)
    ax.set_xlabel("Wall time per planning call (ms), including stop decisions")
    ax.set_title(
        f"Serial replay   /   {first['block']}   /   noise ×{first['noise_scale']:g}",
        loc="left",
    )
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"timing.{ext}", dpi=300)
    plt.close(fig)


def replay_frames(e, series):
    s = e[0]
    model = model_for(s, *e[3:6])
    d = new_episode(model)
    frames = [("initial", 0, float(d.time), d.qpos.copy())]
    for r in series:
        stroke = []
        q, _ = push(model, d, s, np.array(r[17:20]), r[6], stroke)
        require(np.allclose(q, r[14:17], atol=1e-8, rtol=0), "3D replay mismatch")
        frames.append(("stroke", r[3], *stroke[0]))
        frames.append(("settled", r[3], float(d.time), d.qpos.copy()))
    return frames


def draw_scene(ax, s, state, goal, trail):
    # Orthographic projection of the MuJoCo box and vertical cylinder in mm.
    from matplotlib.patches import Polygon, Ellipse

    a = np.deg2rad(54)
    c, b = np.cos(a), np.sin(a)
    R = rotate(-28)

    def project(X):
        X = np.array(X)
        xy = X[..., :2] @ R.T
        xy[..., 1] = b * xy[..., 1] + c * X[..., 2]
        return xy

    ax.set(xlim=(-117, 117), ylim=(-88, 99), aspect="equal")
    ax.axis("off")
    for v in range(-200, 201, 20):
        for line in ([(v, -200, 0), (v, 200, 0)], [(-200, v, 0), (200, v, 0)]):
            ax.plot(*project(line).T, color="#e6edf0", lw=0.5, zorder=0)
    rect = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * SHAPES[s]
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, state[3:7])

    def block(z):
        return project(np.c_[rect, np.full(4, z)] @ rot.reshape(3, 3).T + state[:3] * 1000)

    bottom, top = block(-10), block(10)

    def tip():
        x, y = state[7:9] * 1000
        low, high = project([[x, y, 2], [x, y, 18]])
        ax.add_patch(Ellipse(low, 10, 10 * b, color="#a94617"))
        ax.add_patch(
            Polygon(
                [low + [-5, 0], low + [5, 0], high + [5, 0], high + [-5, 0]],
                color="#d96727",
            )
        )
        ax.add_patch(Ellipse(high, 10, 10 * b, facecolor="#ffb65d", edgecolor="#ae4b17", lw=0.7))

    visible = np.linalg.norm(state[7:9]) < 0.3
    axes = rot.reshape(3, 3)[:2, :2]
    local = axes.T @ (state[7:9] - state[:2])
    face = int(np.argmax(np.abs(local) / SHAPES[s]))
    back = (R @ axes[:, face])[1] * local[face] > 0
    if visible and back:
        tip()
    ax.add_patch(Polygon(bottom, facecolor="#264357"))
    for k in range(4):
        m = (k + 1) % 4
        if top[m, 0] > top[k, 0]:
            ax.add_patch(
                Polygon(
                    [bottom[k], bottom[m], top[m], top[k]],
                    color=["#195671", "#103c56"][k % 2],
                )
            )
    ax.add_patch(Polygon(top, facecolor="#3587a2", edgecolor="#153f56", lw=0.7))
    if visible and not back:
        tip()
    goalxy = rect @ rotate(goal[2]).T + goal[:2]
    outline = project(np.c_[goalxy, np.full(4, 20)])
    for col, lw in [("white", 2.1), ("#162d47", 1.1)]:
        ax.add_patch(
            Polygon(
                outline,
                fill=False,
                edgecolor=col,
                lw=lw,
                ls=(0, (4 / lw, 2 / lw)),
                zorder=3,
            )
        )
    path = project(np.c_[trail, np.full(len(trail), 20)])
    ax.plot(*path.T, "o-", color="#ffdb84", ms=3, lw=1.3, zorder=4)
    ax.plot(*project([*goal[:2], 20]), marker="+", color="white", ms=9, mew=1.7, zorder=5)
    ax.plot(*project([*goal[:2], 20]), marker="+", color="#102e44", ms=8, mew=1, zorder=6)


def captures(rows, steps, out, meta):
    import matplotlib.pyplot as plt

    method = "lookahead" if any(r[2] == "lookahead" for r in rows) else "fixed_150"
    fig, axes = plt.subplots(3, 3, figsize=(10, 8.7))
    fig.subplots_adjust(left=0.025, right=0.975, top=0.91, bottom=0.07, hspace=0.17, wspace=0.04)
    states = []
    for s in range(3):
        key = [s, 0, method]
        e = next(e for e in rows if e[:3] == key)
        frames = replay_frames(e, [r for r in steps if r[:3] == key])
        for phase, k, t, q in frames:
            states.append([s, 0, method, phase, k, t, *q])
        for col, idx in enumerate([0, 1, len(frames) - 1]):
            ax = axes[s, col]
            _, k, t, q = frames[idx]
            trail = [
                v[:2] * 1000
                for stage, _, _, v in frames[: idx + 1]
                if stage != "stroke" or v is q
            ]
            draw_scene(ax, s, q, np.array(e[6:9]), trail)
            if not s:
                ax.set_title(
                    ["Initial pose", "End of first stroke", "Final settled pose"][col],
                    fontweight="bold",
                    fontsize=12,
                )
            h, w = SHAPES[s]
            note = [
                f"{2 * h} × {2 * w} mm",
                f"t = {t:.3f} s",
                f"{k} pushes    /    RMS {e[14]:.2f} mm",
            ][col]
            ax.text(
                0.5,
                -0.025,
                note,
                transform=ax.transAxes,
                ha="center",
                color="#17314a",
                fontsize=10,
            )
    fig.text(
        0.5,
        0.024,
        f"{meta['block']}   /   noise ×{meta['noise_scale']:g}   /   {method}   /   case 0      •      Dashed outline: goal     Yellow: center path     Orange: pusher",
        ha="center",
        fontsize=9,
    )
    write_csv(
        out / "poses_3d.csv",
        "shape_id case_id method phase step time_s x_m y_m z_m qw qx qy qz tip_x_m tip_y_m".split(),
        states,
    )
    for ext in ("pdf", "png"):
        fig.savefig(out / f"pushes_3d.{ext}", dpi=300)
    plt.close(fig)


def export(cache, mode, out):
    specs, n = expand(mode)
    timings = []
    banks = [read_bank(cache, s) for s in range(3)]
    all_metrics = []
    all_pairs = []
    tests = []
    failures = []
    library = [
        [s, mu, a, *act, *read_bank(cache, s)[h, a]]
        for s in range(3)
        for h, mu in enumerate(MUS)
        for a, act in enumerate(ACTIONS)
    ]
    write_csv(out / "library.csv", LIB, library)
    for spec in specs:
        b, seed, scale, names = spec
        group = out / b / f"noise_{scale:g}"
        records = [rec for job in batches(cache, spec, n) for rec in load(job[0])]
        rows, steps = validate(records, spec, n)
        write_csv(group / "episodes.csv", EPI, rows)
        write_csv(group / "steps.csv.gz", STEP, steps)
        meta = dict(block=b, seed=seed, noise_scale=scale)
        timings.extend(benchmark(rows, steps, banks, group, meta))
        if spec == specs[0]:
            sample = (rows, steps, meta)
        failures.extend([[b, seed, scale, *e] for e in rows if not e[15]])
        tests.append(
            dict(
                **meta,
                paired_cases=n * 3,
                episodes=len(rows),
                pushes=len(steps),
                transitions=len(steps) - len(rows),
                min_start_clearance_mm=min(r[-1] for r in steps),
                overlaps=sum(r[-1] < 0 for r in steps),
            )
        )
        samples = {}
        for m in names:
            samples[m], stat = metrics(rows, m)
            sig = fingerprint([e for e in rows if e[2] == m], [r for r in steps if r[2] == m])
            all_metrics.append(dict(**meta, **stat, decisions_sha256=sig))
        rng = np.random.default_rng([seed, 954])
        boot = (rng.integers(n, size=(10000, 3, n)) + n * np.arange(3)[None, :, None]).reshape(
            10000, -1
        )
        for x, y in contrasts(names):
            effect = compare(samples[x], samples[y], boot)
            all_pairs.append(dict(**meta, first=x, second=y, **effect))
        print(
            f"Checked {b} noise {scale:g}x | {len(rows)} episodes | {len(steps)} pushes",
            flush=True,
        )
    write_table(out / "metrics.csv", all_metrics)
    write_table(out / "paired.csv", all_pairs)
    write_table(out / "checks.csv", tests)
    write_csv(out / "failures.csv", ["block", "seed", "noise_scale", *EPI], failures)
    write_table(out / "timing.csv", timings)
    charts(all_metrics, out)
    timing_chart(timings, out / "figures")
    captures(sample[0], sample[1], out / "figures", sample[2])
    return tests, historical_check(out, all_metrics)


def fingerprint(policy_rows, policy_steps):
    # Only the discrete decisions are hashed. Numeric summaries are checked separately.
    events = [[e[0], e[1], e[12], e[13], e[15]] for e in policy_rows]
    events.append([r[6] for r in policy_steps])
    return digest(json.dumps(events, separators=(",", ":")).encode())


def historical_check(out, all_metrics):
    path = ROOT / "reference.csv"
    if not path.exists():
        print("Reference file absent. Skipping historical comparison.")
        return []
    with path.open() as f:
        ref = {(r["block"], float(r["noise_scale"]), r["method"]): r for r in csv.DictReader(f)}
    checks = []
    for m in all_metrics:
        b = m["block"]
        if b not in {q[0] for q in HISTORY}:
            continue
        k = (b, m["noise_scale"], m["method"])
        expected = ref[k]
        checks.append(
            dict(
                block=b,
                noise_scale=k[1],
                method=k[2],
                same_decisions=m["decisions_sha256"] == expected["decisions_sha256"],
                mean_error_abs_diff_mm=abs(m["mean_error_mm"] - float(expected["mean_error_mm"])),
                p95_abs_diff_mm=abs(m["p95_error_mm"] - float(expected["p95_error_mm"])),
                failures_diff=m["failures"] - int(expected["failures"]),
                pushes_diff=m["total_pushes"] - int(expected["total_pushes"]),
            )
        )
    for r in checks:
        r["pass"] = bool(
            r["same_decisions"]
            and r["mean_error_abs_diff_mm"] < 1e-8
            and r["p95_abs_diff_mm"] < 1e-8
            and not (r["failures_diff"] or r["pushes_diff"])
        )
    if checks:
        write_table(out / "regression.csv", checks)
        print(
            f"Historical checks passed: {sum(r['pass'] for r in checks)}/{len(checks)}",
            flush=True,
        )
        if not all(r["pass"] for r in checks):
            print(
                "WARNING: inspect regression.csv for cross-platform differences before publishing."
            )
    return checks


def source_id():
    return digest(Path(__file__).read_bytes())


def runtime():
    import matplotlib

    return dict(
        python=platform.python_version(),
        system=platform.system(),
        machine=platform.machine(),
        numpy=np.__version__,
        mujoco=mj.__version__,
        matplotlib=matplotlib.__version__,
        scipy=version("scipy"),
        pybullet=version("pybullet"),
    )


def record_manifest(folder, mode, tests, checks):
    manifest = dict(
        version=VERSION,
        timing="Serial replay, plan or xplan including stops",
        cpu_model=next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            "unknown",
        )
        if Path("/proc/cpuinfo").exists()
        else platform.processor(),
        mode=mode,
        source_sha256=source_id(),
        environment=runtime(),
        episodes=sum(r["episodes"] for r in tests),
        test_pushes=sum(r["pushes"] for r in tests),
        bank_pushes=1620 + (1080 if xsize(mode) else 0),
        transfer_episodes=xcount(mode),
        transfer_seed=next((g[2] for g in xgroups(folder, mode)), None),
        transfer_cases=3 * xsize(mode),
        transfer_conditions=CONDITIONS,
        transfer_shapes=XS,
        transfer_methods=POLICIES,
        steps_with_start_overlap=sum(r["overlaps"] for r in tests),
        historical_checks=len(checks),
        historical_mismatches=sum(not r["pass"] for r in checks),
        protocol=expand(mode),
        max_pushes=H,
        tolerance_mm=TOL,
        noise_sd_mm_mm_deg=BASE_NOISE.tolist(),
        shapes_half_extents_mm=SHAPES,
        prior_hypotheses=MUS.tolist(),
        bootstrap_samples=10000,
    )
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_csv(
        folder / "files.csv",
        ["path", "sha256"],
        (
            [p.relative_to(folder).as_posix(), digest(p.read_bytes())]
            for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name != "files.csv"
        ),
    )
    return manifest


def verify(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    require(manifest["source_sha256"] == source_id(), "Source differs from manifest")
    with (folder / "files.csv").open() as f:
        files = list(csv.DictReader(f))
    actual = {
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and p != folder / "files.csv"
    }
    require(actual == {r["path"] for r in files}, "Unexpected or missing files")
    for r in files:
        require(
            digest((folder / r["path"]).read_bytes()) == r["sha256"],
            "Changed file " + r["path"],
        )
    specs, n = expand(manifest["mode"])
    expected = sum(n * 3 * len(spec[3]) for spec in specs)
    require(expected + xcount(manifest["mode"]) == manifest["episodes"], "Episode count mismatch")
    print("Verified", len(files), "files and", manifest["episodes"], "episodes.")
    return manifest


def package(folder, archive):
    """Export just the project whitelist and the verified results of this run."""
    files = [
        "planarpush.py",
        "README.md",
        "PROTOCOL.md",
        "requirements.txt",
        "reference.csv",
        "PlanarPush.ipynb",
        ".gitignore",
        ".gitattributes",
        ".github/workflows/test.yml",
        "tests/test_planarpush.py",
        "tools/build_notebook.py",
    ]
    tmp = archive.with_suffix(".writing")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files:
            if (ROOT / f).is_file():
                z.write(ROOT / f, "PlanarPush/" + f)
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                z.write(p, "PlanarPush/results/" + p.relative_to(folder).as_posix())
    with zipfile.ZipFile(tmp) as z:
        require(z.testzip() is None, "Bad ZIP")
    tmp.replace(archive)


# Independent extension. Neither simulator supplies ground truth to the controller.
ENGINES = ("mujoco", "pybullet")
XS = (0, 3, 4)
POLICIES = ("fixed_200", "fixed_125", "scale_only", "scale_shape", "prob95", "mpc95")
CONDITIONS = {"normal": 2.0, "student": 2.0, "bias": 2.0, "under": 1.5, "over": 2.5}
XSEED = 849301
GL_X, GL_W = np.polynomial.legendre.leggauss(48)


def xsize(mode):
    return {"smoke": 2, "full": 100, "engineering": 100}.get(mode, 0)


def xcount(mode):
    return len(XS) * xsize(mode) * len(ENGINES) * len(CONDITIONS) * len(POLICIES)


def probability(q, g, r2, scale):
    """Probability of a true in-tolerance pose under the local flat-prior model."""
    from scipy.special import chndtr

    sigma = scale * BASE_NOISE
    yaw = (q[2] - g[2] + 180) % 360 - 180
    bound = math.degrees(2 * math.asin(TOL / (2 * math.sqrt(r2))))
    lo = max(-9.0, (-bound - yaw) / sigma[2])
    hi = min(9.0, (bound - yaw) / sigma[2])
    if lo >= hi:
        return 0.0
    z = 0.5 * ((hi - lo) * GL_X + (hi + lo))
    theta = np.deg2rad(yaw + sigma[2] * z)
    available = TOL**2 - 4 * r2 * np.sin(theta / 2) ** 2
    d2 = np.sum((q[:2] - g[:2]) ** 2)
    if d2 > (TOL + 12 * sigma[0]) ** 2:
        return 0.0
    values = chndtr(np.maximum(available, 0) / sigma[0] ** 2, 2.0, d2 / sigma[0] ** 2)
    return float(
        np.clip(
            (0.5 * (hi - lo) / math.sqrt(2 * math.pi)) * (GL_W @ (values * np.exp(-0.5 * z * z))),
            0.0,
            1.0,
        )
    )


def mpc(q, g, r2, bank, w, left):
    # Each friction hypothesis is persistent. One shared sequence across hypotheses.
    first = world(q, bank)
    c1 = loss(first, g, r2)
    scores = w @ c1
    if left > 1:
        angle = np.deg2rad(first[:, :, 2, None])
        c, s = np.cos(angle), np.sin(angle)
        x, y, t = np.moveaxis(bank[:, None, :, :], -1, 0)
        dx = first[:, :, 0, None] + c * x - s * y - g[0]
        dy = first[:, :, 1, None] + s * x + c * y - g[1]
        da = np.deg2rad(first[:, :, 2, None] + t - g[2])
        c2 = np.sqrt(dx**2 + dy**2 + 4 * r2 * np.sin(0.5 * da) ** 2)
        best = np.einsum("h,hij->ij", w, c2).min(axis=1)
        scores = 0.12 * scores + 0.88 * np.minimum(scores, best)
    j = int(np.argmin(scores))
    return j if scores[j] < loss(q, g, r2) else -1


def xplan(label, q, g, r2, bank, w, left, scale):
    if label in ("prob95", "mpc95"):
        stop = probability(q, g, r2, scale) >= 0.95
    else:
        stop = loss(q, g, r2) <= threshold(label, r2, scale)
    if stop:
        return -1, "threshold"
    a = (
        mpc(q, g, r2, bank, w, left)
        if label == "mpc95"
        else plan("lookahead", q, g, r2, bank, w, left, -1.0)
    )
    return a, ("no_gain" if a < 0 else "push")


def xscenario(seed, s, i, condition):
    g, mu, floor, mass, noise = scenario(seed, s, i, 2.0)
    rng = np.random.default_rng([seed, s, i, 92])
    if condition == "student":
        noise = 2 * BASE_NOISE * math.sqrt(3 / 5) * rng.standard_t(5, size=noise.shape)
    if condition == "bias":
        noise += rng.choice([-1.0, 1.0], size=3) * 2 * BASE_NOISE
    return g, mu, floor, mass, noise


class Bullet:
    """One DIRECT world per worker. Reset all body/contact state at episode boundaries."""

    def __init__(self, s, mu, floor, mass):
        import pybullet as p

        self.p = p
        if not p.isConnected():
            p.connect(p.DIRECT)
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        p.setPhysicsEngineParameter(
            fixedTimeStep=0.001, numSolverIterations=60, deterministicOverlappingPairs=1
        )

        def body(kind, kg, pos, friction, **params):
            col = p.createCollisionShape(kind, **params)
            obj = p.createMultiBody(kg, col, basePosition=pos)
            p.changeDynamics(
                obj,
                -1,
                lateralFriction=float(friction),
                restitution=0,
                linearDamping=0,
                angularDamping=0,
            )
            return obj

        body(p.GEOM_BOX, 0, [0, 0, -0.02], floor, halfExtents=[1, 1, 0.02])
        a, b = SHAPES[s]
        self.box = body(
            p.GEOM_BOX, mass, [0, 0, 0.01], 1.0, halfExtents=[a / 1000, b / 1000, 0.01]
        )
        self.tip = body(p.GEOM_CYLINDER, 0, [0.5, 0.5, 0.01], mu, radius=0.005, height=0.016)
        for _ in range(100):
            p.stepSimulation()

    def pose(self):
        xyz, quat = self.p.getBasePositionAndOrientation(self.box)
        roll, pitch, yaw = self.p.getEulerFromQuaternion(quat)
        require(
            abs(xyz[2] - 0.01) < 0.002 and max(abs(roll), abs(pitch)) < 0.1,
            "Nonplanar Bullet state",
        )
        return np.array([1000 * xyz[0], 1000 * xyz[1], math.degrees(yaw)])

    def stroke(self, s, obs, aid):
        p = self.p
        route, n, direction, withdraw = path_for(s, obs, aid)
        gap = start_gap(s, self.pose(), route)
        for j, (x, y) in enumerate(route * 0.001):
            vx, vy = 0.025 * (direction if j < n else withdraw)
            p.resetBasePositionAndOrientation(self.tip, [x, y, 0.01], [0, 0, 0, 1])
            p.resetBaseVelocity(self.tip, [vx, vy, 0])
            p.stepSimulation()
        p.resetBasePositionAndOrientation(self.tip, [0.5, 0.5, 0.01], [0, 0, 0, 1])
        p.resetBaseVelocity(self.tip, [0, 0, 0])
        for _ in range(75):
            p.stepSimulation()
        return self.pose(), gap


def xcase(seed, s, i, engine, condition, bank):
    g, mu, floor, mass, noise = xscenario(seed, s, i, condition)
    scale = CONDITIONS[condition]
    r2 = sum(x * x for x in SHAPES[s])
    panel = []
    if engine == "mujoco":
        model = model_for(s, mu, floor, mass)
    for label in POLICIES:
        if engine == "mujoco":
            d = new_episode(model)
            q = pose(d)
        else:
            b = Bullet(s, mu, floor, mass)
            q = b.pose()
        w = PRIOR.copy()
        trace = []
        count = 0
        for k in range(H):
            obs = q + noise[k]
            a, why = xplan(label, obs, g, r2, bank, w, H - k, scale)
            before = q
            prior = w
            gap = None
            if a >= 0:
                if engine == "mujoco":
                    q, gap = push(model, d, s, obs, a)
                else:
                    q, gap = b.stroke(s, obs, a)
                count += 1
                w = update(w, relative(obs, q + noise[k + 1]), bank[:, a])
            trace.append([k + 1, a, why, *before, *obs, *prior, *q, gap])
            if a < 0:
                break
        end = "budget" if count == H else why
        panel.append(
            [s, i, label, *g, mu, floor, mass, *q, count, end, float(loss(q, g, r2)), trace]
        )
    return panel


def xjob(job):
    path, seed, s, ids, engine, condition = job
    bank = read_bank(path.parent, s)
    store(path, [xcase(seed, s, i, engine, condition, bank) for i in ids])


def xgroups(cache, mode):
    n = xsize(mode)
    if not n:
        return
    seed = {"full": XSEED, "smoke": 7321, "engineering": 80417}[mode]
    for engine in ENGINES:
        for condition in CONDITIONS:
            jobs = [
                (
                    cache / f"x_{seed}_{engine}_{condition}_{s}_{i}.gz",
                    seed,
                    s,
                    range(i, min(n, i + 5)),
                    engine,
                    condition,
                )
                for s in XS
                for i in range(0, n, 5)
            ]
            yield engine, condition, seed, jobs


def xsimulate(cache, mode, workers):
    if not xsize(mode):
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        run_group(
            pool,
            bank_job,
            [(cache / f"bank_{s}_{h}.gz", s, h) for s in XS if s >= 3 for h in range(5)],
            "New shape banks",
        )
        for engine, condition, seed, jobs in xgroups(cache, mode):
            run_group(pool, xjob, jobs, f"Transfer | {engine} | {condition}")


def xexport(cache, mode, out):
    if not xsize(mode):
        return []
    root = out / "transfer"
    n = xsize(mode)
    banks = {s: read_bank(cache, s) for s in XS}
    write_csv(
        root / "library.csv",
        LIB,
        (
            [s, mu, a, *act, *banks[s][h, a]]
            for s in XS
            for h, mu in enumerate(MUS)
            for a, act in enumerate(ACTIONS)
        ),
    )
    stats, pairs, detail, checks = [], [], [], []
    for engine, cond, seed, jobs in xgroups(cache, mode):
        folder = root / engine / cond
        rows, steps, calls = [], [], []
        meta = dict(engine=engine, condition=cond, seed=seed, assumed_scale=CONDITIONS[cond])
        panels = [panel for job in jobs for panel in load(job[0])]
        require(len(panels) == n * len(XS), "Incomplete transfer sample")
        for idx, panel in enumerate(panels):
            s, i = XS[idx // n], idx % n
            g, mu, floor, mass, noise = xscenario(seed, s, i, cond)
            r2 = sum(x * x for x in SHAPES[s])
            require([e[2] for e in panel] == list(POLICIES), "Policy mismatch")
            for e in panel:
                label = e[2]
                require(e[:9] == [s, i, label, *g, mu, floor, mass], "Unmatched task")
                trace = e[-1]
                w = PRIOR.copy()
                last = np.array(panel[0][-1][0][3:6])
                count = 0
                for k, t in enumerate(trace):
                    j, a, why = t[:3]
                    q, obs, post, after = map(np.array, (t[3:6], t[6:9], t[9:14], t[14:17]))
                    require(
                        j == k + 1 <= H
                        and np.array_equal(q, last)
                        and np.allclose(q + noise[k], obs, atol=1e-10, rtol=0),
                        "Invalid state or noise",
                    )
                    require(np.allclose(w, post, atol=1e-10, rtol=0), "Posterior mismatch")
                    p = probability(obs, g, r2, CONDITIONS[cond])
                    hit = int(corner_rms(q, g, s) <= TOL)
                    step = [s, i, label, *t, p, hit]
                    steps.append(step)
                    calls.append(
                        (step, (label, obs, g, r2, banks[s], post, H - k, CONDITIONS[cond]))
                    )
                    if a >= 0:
                        count += 1
                        w = update(w, relative(obs, after + noise[k + 1]), banks[s][:, a])
                    else:
                        require(j == len(trace) and np.array_equal(q, after), "Invalid stop")
                    last = after
                require(
                    count == e[12]
                    and e[13] == ("budget" if count == H else why)
                    and e[9:12] == last.tolist()
                    and abs(corner_rms(last, g, s) - e[14]) < 1e-9,
                    "Endpoint mismatch",
                )
                rows.append([*e[:-1], int(e[14] <= TOL)])
        rng = np.random.default_rng([seed, 234])
        rng.shuffle(calls)
        warm = {}
        for step, args in calls:
            label = args[0]
            if warm.get(label, 0) < 5:
                xplan(*args)
                warm[label] = warm.get(label, 0) + 1
        for order, (step, args) in enumerate(calls):
            cpu = time.process_time_ns()
            t0 = time.perf_counter_ns()
            result = xplan(*args)
            wall = time.perf_counter_ns() - t0
            cpu = time.process_time_ns() - cpu
            require(result == tuple(step[4:6]), "Decision replay mismatch")
            step.extend([order, wall, cpu])
        write_csv(
            folder / "episodes.csv",
            "shape_id case_id method goal_x goal_y goal_deg tool_mu table_mu mass_kg final_x final_y final_deg pushes stop error_mm success".split(),
            rows,
        )
        write_csv(
            folder / "decisions.csv.gz",
            "shape_id case_id method decision action reason x0 y0 yaw0 obs_x obs_y obs_yaw prior012 prior025 prior040 prior055 prior072 x1 y1 yaw1 clearance_mm model_probability true_hit timing_order wall_ns cpu_ns".split(),
            steps,
        )
        checks.append(
            dict(
                **meta,
                episodes=len(rows),
                pushes=sum(e[12] for e in rows),
                calls=len(steps),
                overlaps=sum(t[20] is not None and t[20] < 0 for t in steps),
            )
        )
        samples = {}
        for label in POLICIES:
            selected = [e for e in rows if e[2] == label]
            samples[label] = np.array([[e[15], e[14], e[12]] for e in selected])
            for shape in [None, *XS]:
                es = [e for e in selected if shape is None or e[0] == shape]
                ts = [t for t in steps if t[2] == label and (shape is None or t[0] == shape)]
                wall, cpu = np.array([t[-2:] for t in ts]).T / 1e6
                rec = dict(
                    **meta,
                    method=label,
                    shape="all" if shape is None else shape,
                    cases=len(es),
                    failures=sum(1 - e[15] for e in es),
                    threshold_stops=sum(e[13] == "threshold" for e in es),
                    false_stops=sum(e[13] == "threshold" and not e[15] for e in es),
                    no_gain_failures=sum(e[13] == "no_gain" and not e[15] for e in es),
                    budget_failures=sum(e[13] == "budget" and not e[15] for e in es),
                    mean_error_mm=np.mean([e[14] for e in es]),
                    p95_error_mm=np.percentile([e[14] for e in es], 95),
                    mean_pushes=np.mean([e[12] for e in es]),
                    calls=len(ts),
                    wall_median_ms=np.median(wall),
                    wall_p95_ms=np.percentile(wall, 95),
                    cpu_median_ms=np.median(cpu),
                    brier_all_calls=np.mean([(t[21] - t[22]) ** 2 for t in ts]),
                )
                (stats if shape is None else detail).append(rec)
        boot = (
            rng.integers(n, size=(10000, len(XS), n)) + n * np.arange(len(XS))[None, :, None]
        ).reshape(10000, -1)
        for other in POLICIES:
            if other == "prob95":
                continue
            primary = engine == "mujoco" and cond == "normal" and other == "fixed_125"
            pairs.append(
                dict(
                    **meta,
                    first="prob95",
                    second=other,
                    primary_error=int(primary),
                    **compare(samples["prob95"], samples[other], boot),
                )
            )
        print(
            "Verified transfer",
            engine,
            cond,
            len(rows),
            "episodes",
            len(steps),
            "decisions",
            flush=True,
        )
    for name, data in [
        ("metrics", stats),
        ("by_shape", detail),
        ("paired", pairs),
        ("checks", checks),
    ]:
        write_table(root / (name + ".csv"), data)
    primary = next(r for r in pairs if r["primary_error"])
    report = [
        "# Transfer experiment",
        "",
        f"Mode `{mode}`. The independent unit is a shape and case pair. There are {3 * n} such pairs shared across conditions and engines.",
        "",
        "## Prespecified comparison",
        "",
        "MuJoCo, Gaussian noise at twice the base standard deviation. Differences are prob95 minus fixed_125. Negative differences favor prob95 for each listed measure.",
        "",
        "| Measure | Difference | Paired bootstrap 95% interval |",
        "|---|---:|---:|",
    ]
    for key, title in [
        ("error_mm", "Mean corner error (mm), primary"),
        ("failure_pp", "Failures (percentage points)"),
        ("pushes", "Mean pushes"),
    ]:
        report.append(
            f"| {title} | {primary[key]:.5f} | [{primary[key + '_lo']:.5f}, {primary[key + '_hi']:.5f}] |"
        )
    report += [
        "",
        f"Exact two-sided McNemar p for failure status = {primary['p_mcnemar']:.6g}.",
        "",
        "## Diagnostics",
        "",
        f"Initial overlaps across transfer pushes = {sum(r['overlaps'] for r in checks)}.",
        "Report overlaps and any simulation warnings. Inspect the other contrasts as exploratory results. No guarantee of calibrated stopping or hardware performance follows from simulation.",
    ]
    if mode != "full":
        report.insert(1, "**Software test only. Exclude from scientific analyses.**")
    (root / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    xchart(stats, out / "figures")
    return checks


def xchart(stats, out):
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 3, figsize=(12, 6.6), layout="constrained")
    for row, engine in enumerate(ENGINES):
        for col, (key, title) in enumerate(
            [
                ("failures", "Failure rate (%)"),
                ("mean_error_mm", "Mean corner error (mm)"),
                ("mean_pushes", "Mean pushes"),
            ]
        ):
            ax = axs[row, col]
            for i, label in enumerate(POLICIES):
                data = [r for r in stats if r["engine"] == engine and r["method"] == label]
                y = [r[key] * (100 / r["cases"] if col == 0 else 1) for r in data]
                ax.plot(
                    np.arange(5) + 0.09 * (i - 2.5),
                    y,
                    marker="os^DvX"[i],
                    lw=1,
                    ls="none",
                    ms=5,
                    label=label,
                )
            ax.set_xticks(
                range(5),
                ["Gaussian", "Student t", "Bias", "Under", "Over"],
                rotation=25,
                ha="right",
            )
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.25)
            if col == 0:
                ax.set_ylabel(["MuJoCo", "PyBullet"][row], fontweight="bold")
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=6, frameon=False
    )
    for ext in ("pdf", "png"):
        fig.savefig(out / f"transfer.{ext}", dpi=300)
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--mode",
        choices=["full", "history", "validation", "engineering", "smoke"],
        default="full",
    )
    cli.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    cli.add_argument("--work", type=Path, default=ROOT / ".runs")
    cli.add_argument("--verify", type=Path, help="Only verify an existing results directory.")
    cli.add_argument("--fresh", action="store_true", help="Use a new cache for this run.")
    args = cli.parse_args()
    if args.verify:
        verify(args.verify)
        return
    if args.workers < 1:
        cli.error("workers must be positive")
    mode = args.mode
    work = args.work.resolve()
    work.mkdir(exist_ok=True, parents=True)
    key = digest((source_id() + json.dumps(runtime(), sort_keys=True)).encode())[:16]
    cache = work / "cache" / key
    if args.fresh:
        cache = cache / str(time.time_ns())
    print(
        "PlanarPush",
        VERSION,
        "|",
        mode,
        "| CPU workers",
        args.workers,
        "|",
        runtime(),
        flush=True,
    )
    specs, n = expand(mode)
    print(
        "Planned episodes",
        sum(len(q[3]) * n * 3 for q in specs) + xcount(mode),
        "| cache",
        cache,
        flush=True,
    )
    simulate(cache, mode, args.workers)
    xsimulate(cache, mode, args.workers)
    folder = work / f"{mode}-{time.time_ns()}"
    folder.mkdir()
    tests, checks = export(cache, mode, folder)
    extra = xexport(cache, mode, folder)
    manifest = record_manifest(folder, mode, tests + extra, checks)
    verify(folder)
    if manifest["steps_with_start_overlap"]:
        print(
            "WARNING: review the initial tool overlaps reported in checks.csv and transfer/checks.csv."
        )
    archive = work / f"PlanarPush_{mode}.zip"
    package(folder, archive)
    print("Test pushes:", manifest["test_pushes"], "| Results:", folder)
    print("Archive:", archive, flush=True)


if __name__ == "__main__":
    main()
'''

# Repository files
ASSETS = {'README.md': '# PlanarPush 2.0\n\nReproducible CPU experiments on stopping under noisy observations in planar robotic pushing. The controller observes the part after each push and may use up to six pushes. Success requires a true RMS error of at most 2 mm over corresponding corners.\n\n## Run in Google Colab\n\nUpload `PlanarPush.ipynb` to [Colab](https://colab.research.google.com/) and run its single cell on CPU. The default settings are full mode, two workers and Google Drive storage. Authorize the mount when prompted. Check that the printed path starts with `/content/drive/MyDrive/PlanarPush_v2_runs`. Set `USE_DRIVE = False` for temporary runtime storage. No GPU, renderer or private dataset is required. Network access is needed to install uv, Python 3.11 and binary wheels. The notebook uses a separate process and runs the unit tests first.\n\nA new v2 directory and a source/environment fingerprint separate the run from earlier versions. Rerun the same cell to resume completed batches. Do not run two instances against one directory. The final serial replay, analysis, verification and packaging are repeated after a restart. Copy the finished archive before starting another run with the same mode, since the ZIP name is reused. To repeat from zero use a new work directory or the local option `--fresh`.\n\nThe cell requests a download of `PlanarPush_full.zip` after verification. It also saves the archive in the work directory. The archive contains the code, notebook, test suite, documentation, CI workflow and results. Extract it and use the contents of `PlanarPush/` as the repository root, including hidden files. No upload to GitHub is performed. Keep the checkpoint cache outside version control.\n\n## Local execution\n\nUse Linux x86-64 with CPython 3.11. The Colab installer selects 3.11.18 for the PyBullet wheel. Other Python versions may lack a compatible wheel. Start at the repository root.\n\n```bash\npython -m pip install --only-binary=:all: -r requirements.txt\npython -m unittest discover -s tests -v\npython planarpush.py --mode full --workers 2\n```\n\nUse `--work PATH` to choose a directory (default `.runs`). For a software check, use `--mode smoke`. Rebuild the notebook after source or documentation edits with `python tools/build_notebook.py`. Run `python planarpush.py --verify results` inside the extracted run package to check the source and recorded file hashes. A standalone copy of the Python file performs the simulations with the listed dependencies. Keep reference.csv and the project files alongside it to include the historical checks and complete repository assets.\n\n| Mode | Legacy episodes | Transfer episodes | Purpose |\n|---|---:|---:|---|\n| full | 19,800 | 18,000 | Reproduction and new comparison |\n| smoke | 234 | 360 | Software checks only |\n| history | 15,300 | 0 | First five legacy blocks |\n| validation | 4,500 | 0 | Previously examined legacy validation only |\n| engineering | 19,800 | 18,000 | Alternative validation and transfer seeds for software testing |\n\n## Results map\n\n- `manifest.json`, `files.csv` and `checks.csv` document the run. Check `transfer/checks.csv` as well. Inspect all overlaps and regression differences before reporting.\n- `regression.csv` compares only the historical blocks with archived reference values. Numerical mismatches and changes of discrete actions are separate diagnostics.\n- `metrics.csv`, `paired.csv`, `timing.csv`, `failures.csv` and the block folders cover the legacy experiment. Each block contains episodes, pushes and timed planner calls.\n- `transfer/REPORT.md` summarizes the prespecified extension comparison. `transfer/metrics.csv`, `by_shape.csv`, `paired.csv` and the engine/condition folders provide results and trace-level support. Negative differences favor the first method for error, failures and effort.\n- `figures/` includes PDF and PNG charts and MuJoCo 3D pose reconstructions. The figures are regenerated from the run.\n- See [PROTOCOL.md](PROTOCOL.md) for units, estimands, statistical limitations and controller equations. Report simulation results as such. Keep the original outputs even if a method performs poorly.\n\nAll experiments use synthetic observations. The new transfer block reuses 300 matched tasks across engines, noise conditions and policies. The 37,800 episodes must not be treated as independent statistical samples.\n', 'PROTOCOL.md': "# Experimental protocol • 2.0.0\n\n## Study question\n\nWhen a controller observes an uncertain pose, how much does an earlier or later stop change the true endpoint error, probability of failure and number of pushes? A smaller measured stopping threshold demands closer alignment. The final true error tolerance stays at 2 mm. The planner can stop if no action is predicted to improve the cost. Every episode has a six-push cap.\n\n## Legacy blocks and independence\n\n| Block | Seed | Noise multipliers | Methods | Cases per scale | Episodes |\n|---|---:|---|---:|---:|---:|\n| planning_A | 314159 | 1 | 6 | 300 | 1,800 |\n| planning_B | 271828 | 1 | 6 | 300 | 1,800 |\n| margin | 161803 | 1 | 6 | 300 | 1,800 |\n| stress | 577215 | 0.5, 1, 2 | 6 | 300 | 5,400 |\n| thresholds | 731029 | 0.5, 1, 2 | 5 | 300 | 4,500 |\n| validation | 926537 | 0.5, 1, 2 | 5 | 300 | 4,500 |\n\nEach seed generates 100 independent draws for each of three fixed shapes. A case is identified by seed, shape and case ID. Methods share targets, physical properties and noise by step. Noise multipliers reuse these same cases and standardized noise draws. Do not count the 19,800 full-run episodes as independent observations. There are 1,800 distinct case keys, of which 300 are reserved for validation. Repeating a seed reproduces its cases.\n\nThe first five blocks are historical. Earlier single-push feasibility and reset-based calibration pilots are outside this closed-loop protocol. The engineering mode replaces the validation seed with 816438 for software testing. Smoke samples use separate seeds. Neither engineering nor smoke cases enter the full study.\n\n## Planning and stopping\n\nThe block stays on the table between pushes. Only the tool is transferred ideally. In planning_A and planning_B all methods use 2 mm for measured stopping.\n\n| Method | Decision rule |\n|---|---|\n| nominal | One-step cost at tool friction 0.40 |\n| fixed_prior | One-step cost averaged over the uniform prior |\n| latest_only | One-step cost using the last observation and a fresh uniform prior |\n| adaptive | One-step cost with sequential belief updates |\n| lookahead | Two-step evaluation with sequential updates after executed actions |\n| dual | Same two-step evaluation, also forecasting a belief update for each hypothetical first push |\n\nMargin and stress pair adaptive, lookahead and dual with their _margin variants. Only the immediate stopping threshold changes from 2.00 to 1.50 mm. All variants share the same true success criterion, prediction bank, action set and maximum push count.\n\nThresholds and validation use Lookahead throughout. The five rules are fixed_200, fixed_150, fixed_125 (2.00, 1.50 and 1.25 mm), scale_only and scale_shape. For multiplier s, scale_only uses max(0, 2 − 0.5s) mm. The geometry heuristic uses max(0, 2 − 1.96 max(σx, r σθ)) mm, where r is the half-diagonal and the scaled yaw standard deviation is in radians. Both variable rules have access to the assumed noise level. The multiplier 1.96 is heuristic and gives no coverage guarantee for repeated stopping decisions.\n\nFor two-step planning, rank the 108 first actions by expected immediate error and shortlist the top 12. Forecast each of their five hypothetical outcomes using model means, without sampling additional observation noise. Compare staying still with the available second actions. Predicted poses within 2 mm are held. Weight expected immediate cost by 0.12 and subsequent cost by 0.88. The last allowed push uses one-step planning. The second action is replanned after observing the actual simulated endpoint. The two-step forecast retains 2 mm when the immediate stopping threshold changes. This isolates the intervention.\n\n## Model and units\n\n- MuJoCo uses a 1 ms integration step, an elliptic friction cone and a free rigid block on a plane. Shape IDs 0, 1 and 2 denote 90 × 90, 90 × 120 and 120 × 80 mm blocks, all 20 mm thick.\n- Draw the target x uniformly from 19 to 32 mm, y from −14 to 14 mm and yaw from −14 to 14 degrees. Draw the tool coefficient from 0.08 to 0.85, surface coefficient from 0.22 to 0.38 and mass from 0.4 to 0.6 kg, independently and uniformly.\n- Gaussian measurement noise has base standard deviations of 0.18 mm per translational coordinate and 0.20 degrees in yaw. Reuse the same standardized draws for all methods in a case. The fixed likelihood widths are 0.52 mm per translational coordinate and 0.55 degrees for relative yaw. This approximate model ignores correlations in successive measured displacements and varying likelihood widths.\n- The bank uses friction hypotheses 0.12, 0.25, 0.40, 0.55 and 0.72 with a uniform prior, 0.5 kg mass and table coefficient 0.30. Each includes four faces, three fractional offsets, three directions and stroke lengths of 3, 7 and 11 mm. Predictions transform from object to world coordinates before scoring.\n- A cylindrical tip of radius 5 mm follows a prescribed path at 25 mm/s. Position and velocity are imposed at the beginning of each integration step. Each stroke includes a 2 mm approach, 3 mm withdrawal and 75 ms settling. The 100 ms initial settling phase occurs once per episode. Simulated time excludes physical transfers of the tool. The model has no articulated arm, collision-free transfer planner, camera or hardware validation.\n- The start clearance is the signed distance from the tip center to the actual oriented planar rectangle minus the radius. A negative value flags initial overlap. This diagnostic is logged after action selection and never used by the controller. Verify any flagged cases before interpreting their results.\n\n## Validation and reporting\n\nFor the previously examined legacy validation seed the designated comparison is fixed_125 minus fixed_150 at twice the base noise. Report the paired mean final error difference in mm as the primary endpoint, together with the failure difference in percentage points and mean extra pushes. This comparison was selected after exploration of earlier seeds. The legacy validation sample evaluates transfer to new draws in the same simulator and distributions. It is not external validation or formal preregistration. Keep the validation rule fixed through the run. Any revision informed by those results needs a fresh independent sample for confirmation.\n\nThe historical stress comparison is lookahead_margin minus lookahead at twice the base noise, with the paired failure rate difference as the endpoint. Other comparisons are exploratory. Avoid conclusions about superiority based on small differences or unadjusted searches across thresholds.\n\nError is the root mean square distance of corresponding labeled corners in the plane. For center error d, half-diagonal r and yaw difference θ in radians it equals sqrt(d² + 4 r² sin²(θ/2)). The code separately computes the four transformed corners to verify the formula. A square retains labeled corners. A quarter turn is not treated as equivalent to zero.\n\nResults in paired.csv subtract the second method from the first. Negative differences favor the first method for error, failures and pushes. The percentile bootstrap uses 10,000 resamples with replacement within each shape, resampling case pairs as units. The exact two-sided McNemar test uses discordant binary outcomes. Confidence intervals are unadjusted. When no discordances occur a zero-width bootstrap interval does not prove equivalence. Compare means, P95, actual effort and failures together. Never infer a universal success guarantee from a zero-failure sample.\n\n## Historical reference and numerical differences\n\nThe 51 rows in reference.csv summarize archived simulations run with NumPy 2.3.5 and MuJoCo 3.3.7 on Python 3.12 or 3.13. The fingerprint includes each case key, executed action sequence, number of pushes, reason for stopping and binary success. Numerical checks independently require absolute differences below 1e-8 mm for mean and P95. Reference values never enter decision making.\n\nIn a Linux verification run, all 51 discrete fingerprints agreed. At twice the base noise, seed 577215, shape 0, case 87, four methods ended at approximately 0.624 mm versus 0.551 mm in the archived data. The original script also returned 0.624 mm in that Linux environment. Each affected mean changed by about 0.000242 mm, with identical P95, outcome and action count. These strict differences are reported rather than suppressed. Record the manifest with each independent execution.\n\n## Computational measurements\n\nAfter the simulation pool exits, the exporter reconstructs each planner input from the observed pose, goal, shape, action bank, prior or previous posterior, remaining budget and stopping threshold. In each condition it shuffles the calls with a fixed seed derived from the scenario seed and noise scale, warms each method with up to five calls, then measures every decision once in a single process. Every replayed action must match the log, including early stop decisions. No extra call is made after budget exhaustion.\n\nElapsed time uses perf_counter_ns. Process CPU time uses process_time_ns and includes the inner elapsed timer reads. The timed function is plan, including internal forecasts. These measurements exclude physical simulation, sensor generation, posterior updates after a real stroke, I/O and rendering. The push-only median excludes stop decisions. The episode mean sums planning times within each episode before averaging. The benchmark measures planner cost on each policy's own sequence of observations. Calls within an episode are dependent. Shared machines, CPU frequency and timer overhead can affect results. Report the hardware, mode and timing scope. These measurements do not establish a real-time guarantee.\n\n## Pose reconstruction\n\nUse case 0 of each shape in the first condition, regardless of success. The full run uses planning_A, noise ×1 and lookahead. Validation-only runs use fixed_150 at the first noise level. Replaying the recorded strokes in MuJoCo must reproduce each settled planar pose to 1e-8 in mm and degrees. Record initial, end-of-stroke and settled generalized coordinates (metres, quaternion wxyz) with simulation times in seconds. The orthographic figure reconstructs geometry from those coordinates. It is a vector illustration of simulator states, not camera imagery. The outline and center samples are projected at 20 mm height. The final polyline connects settled centers and does not represent continuous motion. Grid spacing is 20 mm. The parked tool lies outside the view. The figure and timing replays add no scored episodes.\n\n## Independent extension in version 2.0\n\nThe original 19,800 episodes are rerun for reproducibility. Their validation results were examined before this extension was designed. They provide no fresh confirmation of the new rule. The extension adds 18,000 episodes from 300 new case keys, for 2,100 distinct case keys across the complete study. This document specifies a planned analysis and is not a formal preregistration.\n\n### Panel and measurement model\n\nThe new seed is 849301. Each of shapes 0, 3 and 4 contributes 100 draws. The dimensions are 90 × 90, 70 × 130 and 140 × 70 mm. The two new rectangles were absent from the legacy panel. Each has its own MuJoCo action bank generated from its known dimensions. This tests transfer of the stopping rule with geometry-specific predictions. It does not establish zero-shot generalization to unknown shapes. The original mass, friction, target and budget distributions are retained. Software tests use seed 7321 or 80417 instead.\n\nBoth engines use each draw with each of six policies and five conditions. The true Gaussian base scale for the extension is 2, giving standard deviations of 0.36 mm, 0.36 mm and 0.40 degrees. All cases share observations by step within the relevant noise model, with different true poses as the policies diverge.\n\n| Condition | Observation error | Scale assumed for stopping |\n|---|---|---:|\n| normal | Independent Gaussian | 2 |\n| student | Independent Student t with five degrees of freedom, scaled to equal variance | 2 |\n| bias | Gaussian plus a persistent independently signed one-standard-deviation shift per coordinate | 2 |\n| under | Same draws as normal | 1.5 |\n| over | Same draws as normal | 2.5 |\n\nThe mismatch conditions change the supplied scale by ±25%. Estimator likelihood widths remain fixed. The two engines share the same MuJoCo bank, including in PyBullet. This deliberately tests simulator mismatch without refitting. The PyBullet DIRECT model uses a fixed floor box, dynamic part, prescribed cylinder, 1 ms step, 60 solver iterations and nominal pairwise friction through unit block friction. The initial settling period, paths and withdrawals follow the legacy schedule. Engine contact laws and solver details differ. No physical arm or camera is modeled.\n\n### Stopping and planning\n\nThe four controls fixed_200, fixed_125, scale_only and scale_shape use the legacy lookahead with their respective measured thresholds. Prob95 uses the same actions and planner with a probability gate. All methods may also stop when no predicted improvement exists or the budget ends. Report these outcomes separately. The probability is a local, single-observation approximation under a flat pose prior and a Gaussian observation model. It does not condition on the full trajectory or the fact that a particular observation has triggered a stop.\n\nLet d be the measured center distance, a the signed measured yaw residual in radians, r the half-diagonal, σ the assumed translational standard deviation, τ the yaw standard deviation in radians and Z a standard normal variable. Under the working model, squared translation error divided by σ² is noncentral chi-square with two degrees of freedom and noncentrality d²/σ². For each Z, the remaining translation allowance is\n\n```text\nB(Z) = 2² − 4 r² sin²((a + τ Z)/2)\np = E[ F_noncentral_chi2(df=2, nc=d²/σ²)(max(0, B(Z))/σ²) ]\n```\n\nStop when p ≥ 0.95. Integrate over the locally feasible yaw interval within ±9 standard deviations using 48-point Gauss–Legendre quadrature. Return zero for translations more than 12 standard deviations beyond tolerance. Distant wrapped yaw modes are negligible for the studied noise levels. This is a model score. Neither the nominal 95% gate nor a zero-failure sample proves a repeated-decision reliability guarantee.\n\nMpc95 uses the same probability gate with discrete model predictive control. It enumerates 108 first actions and all 108 second actions plus an optional hold. One common second action is scored across the five persistent friction hypotheses. The cost combines expected first and second errors with weights 0.12 and 0.88. Only the first action executes before replanning. The final step minimizes expected one-step error. This comparator changes both action search and the information available to the second-stage prediction relative to the shortlisted lookahead. It is an internal exhaustive MPC baseline.\n\n### Statistical plan and audit\n\nThe primary extension endpoint is the paired difference in mean true final corner RMS error, prob95 minus fixed_125, under MuJoCo normal noise. The comparator was selected using legacy work. Report the two-sided 95% stratified paired bootstrap interval, failure-rate difference, exact McNemar result and mean change in pushes. Also report performance against the scale-based controls and exhaustive MPC across both engines. These additional contrasts are exploratory with unadjusted intervals. Never pool repeated engines, policies or conditions as independent cases. Fresh conclusions after tuning require new case draws.\n\nThe extension saves every observed decision, including action −1 for early termination. Decision files include pre-action poses, posterior weights available before planning, post-action states, gap in mm, model probability, true pre-action success and serial timings. A blank gap denotes no stroke. The descriptive Brier score averages squared probability errors over all observed decisions within a policy. Different policies visit different states. Timing follows the legacy replay design and includes the selected gate and planner, excluding diagnostics and physics. The replay validates actions, reasons, posterior updates, noise and final error. Initial overlaps are reported without silently excluding cases. Investigate any such events and report sensitivity before interpreting a contact-sensitive comparison.\n", 'requirements.txt': 'numpy==2.3.5\nmujoco==3.3.7\nmatplotlib==3.10.8\nscipy==1.16.3\npybullet==3.2.7\n', 'reference.csv': 'block,seed,noise_scale,method,cases,failures,success_rate,mean_error_mm,p95_error_mm,mean_pushes,total_pushes,failed_tolerance,failed_budget,failed_no_gain,decisions_sha256\nplanning_A,314159,1.0,nominal,300,12,0.96,1.2463370412847528,1.9301471144181186,3.8933333333333335,1168,12,0,0,bed11cc8e4a0f2c1c6a1ecc3597be45331688ee5a56f2eef3e9429a0a0c87e54\nplanning_A,314159,1.0,fixed_prior,300,11,0.9633333333333334,1.2327510677790336,1.9700808000427161,3.8866666666666667,1166,11,0,0,b93ef11d515b182df73dab0e9163b2ff89b7386a651001f56afe334d7ffdbff9\nplanning_A,314159,1.0,latest_only,300,10,0.9666666666666667,1.2214519410925706,1.9686711975693945,3.8966666666666665,1169,10,0,0,0e365424c2f1b681cd24ba26864248ac449cf19f2b520db6ff0fe86306f371a2\nplanning_A,314159,1.0,adaptive,300,10,0.9666666666666667,1.2190744369472464,1.9686711975693945,3.89,1167,10,0,0,79f03de211624735e2955601e62ac08d7ddbede2e6136504af5a9802a4c0898e\nplanning_A,314159,1.0,lookahead,300,4,0.9866666666666667,0.6815694943349432,1.3208010296105575,4.3566666666666665,1307,4,0,0,7a003b2ae1cfe28d0d0cbe9548ace3ac5084fdedeb0db6e7f631d64b14dceaa8\nplanning_A,314159,1.0,dual,300,3,0.99,0.675141069801356,1.3208010296105575,4.373333333333333,1312,3,0,0,18bba616cba930e198c9210f80c0d918df47e2945129e691607d7a105c64a1e8\nplanning_B,271828,1.0,nominal,300,8,0.9733333333333334,1.2342094655810536,1.8914709310534774,3.97,1191,8,0,0,875bde8068575ccdad4124108ee20ea42935452580759e6e5ba65c28c20e8eb2\nplanning_B,271828,1.0,fixed_prior,300,8,0.9733333333333334,1.233522139193794,1.919013749381502,3.96,1188,8,0,0,bceed1b7e29e8a685ef8bd57715627a51ce318081cef1e0c3dfb197db2fe2f72\nplanning_B,271828,1.0,latest_only,300,4,0.9866666666666667,1.2006811523794871,1.823123023899472,3.9466666666666668,1184,4,0,0,aa3ac51d11e108f0be87f853feb0d529b10d6ce0d972fe4de0406579fa4d4ee1\nplanning_B,271828,1.0,adaptive,300,4,0.9866666666666667,1.1976102683153032,1.8150495820948147,3.94,1182,4,0,0,f52052c13e7d4240d4af5e7239c2fadf0153e16a24ad432bdda505665bcff343\nplanning_B,271828,1.0,lookahead,300,12,0.96,0.6993562402108595,1.773620570885124,4.406666666666666,1322,12,0,0,1878a551d43861caba85b2def10d91f33d0be3551f8de4e61044216105592a86\nplanning_B,271828,1.0,dual,300,11,0.9633333333333334,0.7068845356665265,1.773620570885124,4.3933333333333335,1318,11,0,0,db6d232e2c4647aafa17893fe95268a4c9c446d8ff4d7ee221a98bc762c69edd\nmargin,161803,1.0,adaptive,300,11,0.9633333333333334,1.1788983482644957,1.954780019987867,3.933333333333333,1180,11,0,0,4010c55f9a76f0790f8694687634b2b956a487ec4e3b76ab89a9fb8935df151c\nmargin,161803,1.0,adaptive_margin,300,0,1.0,1.0265996485573863,1.5395265382799816,4.306666666666667,1292,0,0,0,30f85bb9fce65f22faad80b511f7acbec4ace893223e46ceb5e50099e0fde326\nmargin,161803,1.0,lookahead,300,15,0.95,0.7430257195788488,1.9988693240314885,4.296666666666667,1289,15,0,0,af30654faf88ad5dd6df08e67dd680b6c3910690b5c373b3fa1d2770e2b53128\nmargin,161803,1.0,lookahead_margin,300,0,1.0,0.6297367429543257,1.166072112320434,4.446666666666666,1334,0,0,0,8d2802a261abeebd39eea8f05e1c0d5edf4646f67bc4b2187a0e944069212388\nmargin,161803,1.0,dual,300,16,0.9466666666666667,0.7463960778475933,2.0065474449141085,4.3,1290,16,0,0,5c150533ca16b82594015c4837c9fb8ad8a1cfdcd069333e762721a9bd243cc8\nmargin,161803,1.0,dual_margin,300,0,1.0,0.6220492651159133,1.1358630286507032,4.47,1341,0,0,0,e6582634ee03976278a8ec3a06094665ddc7900f5e0993863945375c7b51c121\nstress,577215,0.5,adaptive,300,4,0.9866666666666667,1.2073841765573343,1.9035265508745849,3.92,1176,4,0,0,46a55eb4e667ea148a7dee4ccd4e7431914ab3ee494d52b1b8126eab80fa6d52\nstress,577215,0.5,adaptive_margin,300,1,0.9966666666666667,1.0487475010888905,1.5011757256531348,4.226666666666667,1268,0,0,1,d7d1b1f83f1bc868f2d9174b21ec2af06c8944946e5e8ba9b73b3d3c957758d8\nstress,577215,0.5,lookahead,300,4,0.9866666666666667,0.662954532093453,1.2989262510074415,4.283333333333333,1285,4,0,0,ac28c5332b85603b761cea85833e05b42a92620b75dfabebed0aef3a4be783c2\nstress,577215,0.5,lookahead_margin,300,0,1.0,0.6089040183181207,1.1101685598538902,4.3566666666666665,1307,0,0,0,3d312d5144a25d72d1a44c279a9ee853d4453f69ff42b014927034d0e76d54eb\nstress,577215,0.5,dual,300,4,0.9866666666666667,0.6559663245329891,1.2783603904415757,4.286666666666667,1286,4,0,0,d6c44a7edd399750c64971590a7be2409f359c6ab5f489848083b73964c61210\nstress,577215,0.5,dual_margin,300,0,1.0,0.6019158107576567,1.1101685598538902,4.36,1308,0,0,0,8f6e7957cbde8331e5015fd8a21bcff809730c05d1753f1541a1f4105a798c9e\nstress,577215,1.0,adaptive,300,11,0.9633333333333334,1.2013332713978104,1.968359130292473,3.9633333333333334,1189,11,0,0,050ddbfaf60cfb56b5072453f452a6a4c66767f48d9f8ff39202949be77b2776\nstress,577215,1.0,adaptive_margin,300,0,1.0,1.035621412578502,1.4922154686623708,4.326666666666667,1298,0,0,0,55bdeedff9ab84e372be211f24a550de8042d1b2dca79a1033e87576ce962d41\nstress,577215,1.0,lookahead,300,7,0.9766666666666667,0.7085722889682968,1.5747339274479653,4.32,1296,7,0,0,cbe6ddba9934487d82e9ffb27dd3dde57b197c0bc991feaf7a30e60e8b675024\nstress,577215,1.0,lookahead_margin,300,0,1.0,0.6390930850022289,1.1579290477618367,4.43,1329,0,0,0,5d8f7473132e9a3f1caf1fc22b699a38ff164a55138d91f7ddf91881dbb92191\nstress,577215,1.0,dual,300,7,0.9766666666666667,0.6928387368472401,1.6721394319591305,4.346666666666667,1304,7,0,0,625a42955540deb4d00aa76e01fcf75ea11f763d9f8df57c1669c65e5b8731c7\nstress,577215,1.0,dual_margin,300,0,1.0,0.6205458942245818,1.0758200181814708,4.46,1338,0,0,0,d433bde3c64be86a1b7fd1484a9299c60d7c450146cc45a1f639b72c9a1762cc\nstress,577215,2.0,adaptive,300,12,0.96,1.2044268266193743,1.9569815048235004,4.09,1227,12,0,0,f6b6ed9d33af3856b7285e53b40064f539eabe9bce35ab7c6dc046128684fbeb\nstress,577215,2.0,adaptive_margin,300,2,0.9933333333333333,1.1021727533829484,1.7094559780918765,4.52,1356,2,0,0,44b247ff868c228b7094cd311364ae713f5955a70736f9f79e9b6fdd7e773e9a\nstress,577215,2.0,lookahead,300,22,0.9266666666666666,0.9439469426942486,2.0957641325456255,4.45,1335,22,0,0,c49bcbc99b4e1b16fe5f57172539f53dff130f89170854340d54726a582adcdf\nstress,577215,2.0,lookahead_margin,300,3,0.99,0.8200977754268358,1.5543893165054063,4.796666666666667,1439,3,0,0,e7b7d9bb971e852903d4dc5ee6bf780be47d56824d4fc774b23f141b44e6a290\nstress,577215,2.0,dual,300,24,0.92,0.9608564777970905,2.0957641325456255,4.446666666666666,1334,24,0,0,f0f5c1cf1eccc12e511a4851965059488ba0fa05e41870313dd39efde7d336fe\nstress,577215,2.0,dual_margin,300,3,0.99,0.824740774750644,1.575578823467583,4.796666666666667,1439,3,0,0,e2b7123f68b996d8aca8d230e01d5abeb26fc1e4249b1af8721c23b4f558b91c\nthresholds,731029,0.5,fixed_200,300,3,0.99,0.624707555056422,1.1623380461737935,4.29,1287,3,0,0,d4743c7b7ab01b0c649c15db6adeb75329bf558e9954dc0859c1140edff6e731\nthresholds,731029,0.5,fixed_150,300,0,1.0,0.5904011914012139,1.003764531855933,4.336666666666667,1301,0,0,0,f3930ab715e6026a69f43e83ead27f5e28234da523345e4c49540dc9a10617c4\nthresholds,731029,0.5,fixed_125,300,0,1.0,0.5799490521835498,0.9851847604736086,4.37,1311,0,0,0,f7dcbd5acdddd3e5bc70c31af805171cb6b19d45d5a3d43447608c4ed95f20af\nthresholds,731029,0.5,scale_only,300,0,1.0,0.5989535810637839,1.07794400210146,4.32,1296,0,0,0,4164a983e15d83b45264bbb1798e2523b889f6431f21fc150b49781320159451\nthresholds,731029,0.5,scale_shape,300,0,1.0,0.6027337903757385,1.087372016850242,4.316666666666666,1295,0,0,0,c566d56caba08d8fb343282392eb95d909c0cf4922e6ecb72f358fe5d57309ab\nthresholds,731029,1.0,fixed_200,300,7,0.9766666666666667,0.6959473317587029,1.6411299874689258,4.33,1299,7,0,0,8f3aeb279bc8d4c2ee74a4ffa6a3428837b0bcfb09f189d7220ab7eb480745df\nthresholds,731029,1.0,fixed_150,300,0,1.0,0.6217354074910667,1.074691644113116,4.443333333333333,1333,0,0,0,3bf0ed6f7ce8c0daf4ab9c3f2b8102c6852ad45ef7a01024fbcf30b241616f6f\nthresholds,731029,1.0,fixed_125,300,0,1.0,0.6155436474617751,1.059474248296869,4.493333333333333,1348,0,0,0,e57af4a53e3d6d93099ef6c6fc58f6be55d13b07e929b84375bc2514b258337c\nthresholds,731029,1.0,scale_only,300,0,1.0,0.6217354074910667,1.074691644113116,4.443333333333333,1333,0,0,0,3bf0ed6f7ce8c0daf4ab9c3f2b8102c6852ad45ef7a01024fbcf30b241616f6f\nthresholds,731029,1.0,scale_shape,300,0,1.0,0.6236404739403377,1.0775645107433551,4.446666666666666,1334,0,0,0,b2074698ca06154455bdeb52bc23d3128f0c90dcf98c620a66c5851b066accbd\nthresholds,731029,2.0,fixed_200,300,25,0.9166666666666666,0.9157438679145775,2.2175417974667377,4.466666666666667,1340,25,0,0,afc23abc7637e6646b4e08a7f1a307f05cc445350e33f4c1d70b7f191e9ce0c8\nthresholds,731029,2.0,fixed_150,300,3,0.99,0.8005046495849003,1.4754593981585724,4.823333333333333,1447,3,0,0,5db39533c75ff471b5057489b00186e34b6399444f96167e2af73de5897813a3\nthresholds,731029,2.0,fixed_125,300,0,1.0,0.7754390796253531,1.4537527170419389,5.04,1512,0,0,0,357a144f13a1df94b3bfba4d01b863b58b18758965e6a0025361884aea7b49c2\nthresholds,731029,2.0,scale_only,300,0,1.0,0.7898058451928271,1.4537527170419389,5.246666666666667,1574,0,0,0,a9291b0e661b971f49699584034b1a5372a0bda4a7b7b87568370ecd7662556e\nthresholds,731029,2.0,scale_shape,300,0,1.0,0.7857791459463268,1.4537527170419389,5.21,1563,0,0,0,d74eeefa1d9d23836171fc0832f99d9446ded00691d0aff83c4b4a4760b9813d\n', '.gitignore': '__pycache__/\n*.py[cod]\n.runs/\n.ipynb_checkpoints/\n.DS_Store\n.venv/\n*.partial\n*.writing\n*.zip\n.ruff_cache/\nPlanarPush_v2_runs/\n', '.gitattributes': '* text=auto eol=lf\n*.png binary\n*.pdf binary\n*.gz binary\n', '.github/workflows/test.yml': 'name: PlanarPush\non: [push, pull_request, workflow_dispatch]\npermissions:\n  contents: read\njobs:\n  smoke:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v4\n      - uses: actions/setup-python@v5\n        with:\n          python-version: "3.11"\n      - run: python -m pip install --only-binary=:all: -r requirements.txt\n      - run: python -m unittest discover -s tests -v\n      - run: python tools/build_notebook.py\n      - run: git diff --exit-code PlanarPush.ipynb\n      - run: python planarpush.py --mode smoke --workers 2\n', 'tests/test_planarpush.py': '"""Run from the project root with python -m unittest discover -s tests."""\n\nimport tempfile\nimport unittest\nfrom pathlib import Path\nimport planarpush as p\nimport numpy as np\n\n\nclass TestPlanarPush(unittest.TestCase):\n    def test_protocol(self):\n        known = {b[1] for b in p.HISTORY}\n        self.assertNotIn(p.CONFIRM[1], known)\n        for mode, expected in [\n            ("full", 19800),\n            ("engineering", 19800),\n            ("validation", 4500),\n            ("history", 15300),\n            ("smoke", 234),\n        ]:\n            specs, n = p.expand(mode)\n            self.assertEqual(n * 3 * sum(len(b[3]) for b in specs), expected)\n            if mode not in ("validation", "full"):\n                self.assertNotIn(p.CONFIRM[1], {b[1] for b in specs})\n\n    def test_stops(self):\n        for key, target in [\n            ("fixed_200", 2.0),\n            ("fixed_150", 1.5),\n            ("lookahead_margin", 1.5),\n            ("fixed_125", 1.25),\n        ]:\n            self.assertEqual(p.threshold(key, 4050.0, 2.0), target)\n            self.assertEqual(p.planner(key), "lookahead")\n        self.assertEqual(p.TOL, 2.0)\n        self.assertLess(p.threshold("scale_shape", 5625, 2), p.threshold("scale_shape", 5625, 1))\n\n    def test_corner_metric(self):\n        rng = np.random.default_rng(42)\n        for shape, (x, y) in enumerate(p.SHAPES):\n            for _ in range(50):\n                a, b = rng.normal(size=(2, 3)) * [25, 14, 200]\n                self.assertAlmostEqual(\n                    p.loss(a, b, x * x + y * y), p.corner_rms(a, b, shape), places=10\n                )\n        self.assertAlmostEqual(p.corner_rms([3, 4, 360], [0, 0, 0], 0), 5.0)\n\n    def test_frames(self):\n        before = np.array([8.0, 3.0, 77.0])\n        delta = np.array([[[4.0, 5.0, 7.0]]])\n        after = p.world(before, delta)[0, 0]\n        np.testing.assert_allclose(p.relative(before, after), delta[0, 0], atol=1e-12)\n\n    def test_paired_observations(self):\n        a = p.scenario(6103, 0, 17, 0.5)\n        b = p.scenario(6103, 0, 17, 2)\n        np.testing.assert_array_equal(a[0], b[0])\n        self.assertEqual(a[1:4], b[1:4])\n        np.testing.assert_array_equal(a[4] * 4, b[4])\n\n    def test_belief(self):\n        obs = np.array([1.0, 2.0, 3.0])\n        means = np.tile(obs, (5, 1))\n        np.testing.assert_allclose(p.update(p.PRIOR, obs, means), p.PRIOR)\n        means[2] += 10\n        post = p.update(p.PRIOR, obs, means)\n        self.assertAlmostEqual(post.sum(), 1.0)\n        self.assertLess(post[2], post[1])\n\n    def test_statistics(self):\n        self.assertEqual(p.mcnemar(0, 0), 1)\n        self.assertEqual(p.mcnemar(0, 19), 2 / 2**19)\n        self.assertEqual(p.mcnemar(4, 0), 0.125)\n\n    def test_cache(self):\n        with tempfile.TemporaryDirectory() as root:\n            f = Path(root) / "case.gz"\n            p.store(f, [[1.0, 2.0]])\n            self.assertEqual(p.load(f), [[1.0, 2.0]])\n            f.write_bytes(f.read_bytes()[:10])\n            self.assertFalse(p.intact(f))\n\n    def test_persistent_object(self):\n        model = p.model_for(0, 0.4, 0.3, 0.5)\n        d = p.new_episode(model)\n        initial = p.pose(d)\n        for i in range(2):\n            end, clearance = p.push(model, d, 0, p.pose(d), p.ACTIONS.index((0, 0.0, 0.0, 7.0)))\n            self.assertGreater(clearance, 0)\n            self.assertGreater(end[0] - initial[0], 5 * (i + 1))\n            np.testing.assert_array_equal(end, p.pose(d))\n\n    def test_capture_preserves_dynamics(self):\n        model = p.model_for(1, 0.25, 0.3, 0.5)\n        a, b = p.new_episode(model), p.new_episode(model)\n        frames = []\n        for action in [12, 38]:\n            obs = p.pose(a)\n            p.push(model, a, 1, obs, action)\n            p.push(model, b, 1, obs, action, frames)\n            np.testing.assert_array_equal(a.qpos, b.qpos)\n            np.testing.assert_array_equal(a.qvel, b.qvel)\n            self.assertLess(frames[-1][0], b.time)\n        self.assertEqual(len(frames), 2)\n\n    def test_serial_timing(self):\n        from unittest.mock import patch\n\n        bank = np.zeros((5, len(p.ACTIONS), 3))\n        e = [\n            0,\n            0,\n            "adaptive",\n            0,\n            0,\n            0,\n            7.0,\n            0.0,\n            0.0,\n            0,\n            0,\n            0,\n            1,\n            "observed_tolerance",\n            0,\n            1,\n            0,\n            2.0,\n        ]\n        step = [0] * 32\n        step[6] = 3\n        step[17:23] = [0.0, 0.0, 0.0, 7.0, 0.0, 0.0]\n        step[25:30] = list(p.PRIOR)\n        with (\n            tempfile.TemporaryDirectory() as root,\n            patch.object(p, "plan", side_effect=lambda *a: 3 if a[6] == 6 else -1),\n        ):\n            result = p.benchmark([e], [step], [bank], Path(root), dict(seed=1, noise_scale=1))[0]\n            self.assertEqual((result["calls"], result["pushes"], result["stop_calls"]), (2, 1, 1))\n            self.assertGreaterEqual(result["cpu_mean_ms"], 0)\n            self.assertTrue((Path(root) / "decisions.csv.gz").exists())\n\n    def test_transfer_counts(self):\n        self.assertEqual(p.xcount("full"), 18000)\n        self.assertEqual(p.xcount("smoke"), 360)\n        self.assertNotIn(p.XSEED, {q[1] for q in p.expand("full")[0]})\n        self.assertNotIn(\n            p.XSEED, {next(p.xgroups(Path("."), m))[2] for m in ["smoke", "engineering"]}\n        )\n\n    def test_probability_by_sampling(self):\n        rng = np.random.default_rng(997)\n        g = np.zeros(3)\n        for q in [\n            np.array([0.9, 0.1, 0.5]),\n            np.array([1.65, 0.5, 0.65]),\n            np.array([0.0, 0.0, 0.0]),\n        ]:\n            estimate = p.probability(q, g, 6125, 2.0)\n            draws = q + rng.normal(size=(200000, 3)) * 2 * p.BASE_NOISE\n            self.assertAlmostEqual(estimate, np.mean(p.loss(draws, g, 6125) <= 2.0), delta=0.004)\n        self.assertEqual(p.probability(np.array([20.0, 0.0, 0.0]), g, 6125, 2.0), 0.0)\n\n    def test_mpc_exhaustive(self):\n        rng = np.random.default_rng(481)\n        bank = rng.normal(size=(5, 9, 3)) * 3\n        q = np.array([1.0, 1.0, 35.0])\n        g = np.array([13.0, 2.0, 15.0])\n        a = p.mpc(q, g, 4050, bank, p.PRIOR, 2)\n        direct = []\n        for j in range(9):\n            first = p.world(q, bank)[:, j]\n            c1 = p.PRIOR @ p.loss(first, g, 4050)\n            second = np.array([p.world(v, bank[h : h + 1])[0] for h, v in enumerate(first)])\n            c2 = (p.PRIOR @ p.loss(second, g, 4050)).min()\n            direct.append(0.12 * c1 + 0.88 * min(c1, c2))\n        self.assertEqual(a, int(np.argmin(direct)) if min(direct) < p.loss(q, g, 4050) else -1)\n\n    def test_bullet_centered_contact(self):\n        b = p.Bullet(3, 0.4, 0.3, 0.5)\n        q = b.pose()\n        after, gap = b.stroke(3, q, p.ACTIONS.index((0, 0.0, 0.0, 7.0)))\n        self.assertAlmostEqual(gap, 2.0, places=6)\n        self.assertTrue(5.0 < after[0] - q[0] < 9.0)\n        self.assertLess(abs(after[1]), 1.0)\n\n    def test_mismatch_reuses_measurements(self):\n        normal = p.xscenario(7321, 3, 0, "normal")\n        for name in ("under", "over"):\n            for a, b in zip(normal, p.xscenario(7321, 3, 0, name)):\n                np.testing.assert_array_equal(a, b)\n        bias = p.xscenario(7321, 3, 0, "bias")[-1] - normal[-1]\n        np.testing.assert_allclose(bias, bias[[0] * len(bias)], atol=1e-12)\n\n\nif __name__ == "__main__":\n    unittest.main()\n', 'tools/build_notebook.py': '"""Build one self-contained Colab cell. The source is copied verbatim from planarpush.py."""\n\nfrom pathlib import Path\nimport json\n\nROOT = Path(__file__).resolve().parents[1]\nassets = [\n    "README.md",\n    "PROTOCOL.md",\n    "requirements.txt",\n    "reference.csv",\n    ".gitignore",\n    ".gitattributes",\n    ".github/workflows/test.yml",\n    "tests/test_planarpush.py",\n    "tools/build_notebook.py",\n]\nbootstrap = """# PlanarPush | one cell | CPU | rerun to resume\nMODE = "full"         # full, smoke, history, validation, engineering\nUSE_DRIVE = True     # True keeps checkpoints after a Colab runtime reset\nWORKERS = 2           # CPU worker processes\n\nimport os, sys, subprocess, tempfile, json, zipfile\nfrom pathlib import Path\nroot=Path(tempfile.mkdtemp(prefix=\'planarpush_\'))\ntry:\n    from google.colab import drive\nexcept ImportError:\n    drive=None\nif USE_DRIVE and drive is not None:\n    drive.mount(\'/content/drive\')\n    work=Path(\'/content/drive/MyDrive/PlanarPush_v2_runs\')\nelse:\n    work=Path.cwd()/\'PlanarPush_v2_runs\'\nwork.mkdir(exist_ok=True,parents=True)\nprint(\'PlanarPush | CPU |\',MODE,\'| checkpoints and outputs:\',work,flush=True)\n\n# Complete simulator, planners, paired analysis and checks\nSOURCE = r\'\'\'"""\ntail = """(root/\'planarpush.py\').write_bytes(SOURCE.encode(\'utf-8\'))\nfor name,contents in ASSETS.items():\n    dst=root/name\n    dst.parent.mkdir(exist_ok=True,parents=True)\n    dst.write_bytes(contents.encode(\'utf-8\'))\nsubprocess.run([sys.executable,str(root/\'tools/build_notebook.py\')],check=True)\nprint(\'Preparing an isolated Python 3.11 runtime and binary wheels...\', flush=True)\npackages=root/\'installer\'\nsubprocess.run([sys.executable,\'-m\',\'pip\',\'install\',\'--disable-pip-version-check\',\'-q\',\'--target\',str(packages),\'uv==0.14.0\'],check=True)\nuv=str(packages/\'bin\'/\'uv\')\nenv=dict(os.environ,PYTHONPATH=\'\',PYTHONNOUSERSITE=\'1\',MPLBACKEND=\'Agg\',PYTHONUTF8=\'1\',UV_LINK_MODE=\'copy\')\nsubprocess.run([uv,\'venv\',\'--python\',\'3.11.18\',str(root/\'runtime\')],check=True,env=env)\npython=str(root/\'runtime\'/\'bin\'/\'python\')\nsubprocess.run([uv,\'pip\',\'install\',\'--only-binary\',\':all:\',\'--python\',python,\'-r\',str(root/\'requirements.txt\')],check=True,env=env)\nsubprocess.run([python,\'-m\',\'unittest\',\'discover\',\'-s\',\'tests\',\'-v\'],cwd=root,check=True,env=env)\ncmd=[python,\'-u\',str(root/\'planarpush.py\'),\'--mode\',MODE,\'--work\',str(work),\'--workers\',str(WORKERS)]\nwith subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,text=True) as proc:\n    try:\n        for line in proc.stdout:\n            print(line,end=\'\',flush=True)\n    except KeyboardInterrupt:\n        proc.terminate()\n        raise\n    if proc.wait():raise RuntimeError(\'See simulation log above. Rerun this cell to resume.\')\narchive=work/f\'PlanarPush_{MODE}.zip\'\nwith zipfile.ZipFile(archive) as z:\n    summary=json.loads(z.read(\'PlanarPush/results/manifest.json\'))\n    print(\'Completed\',summary[\'episodes\'],\'episodes |\',summary[\'test_pushes\'],\'test pushes\')\n    if summary[\'transfer_episodes\']:print(z.read(\'PlanarPush/results/transfer/REPORT.md\').decode())\n    if summary[\'steps_with_start_overlap\']:print(\'Review initial overlaps in checks.csv and transfer/checks.csv.\')\n    if summary[\'historical_mismatches\']:print(\'Review results/regression.csv before reporting results.\')\ntry:\n    from google.colab import files\nexcept ImportError:\n    print(\'Saved\',archive)\nelse:\n    files.download(str(archive))\n"""\n\n\ndef build():\n    source = (ROOT / "planarpush.py").read_text(encoding="utf-8")\n    bundle = {name: (ROOT / name).read_text(encoding="utf-8") for name in assets}\n    code = (\n        bootstrap + source + "\'\'\'\\n\\n# Repository files\\nASSETS = " + repr(bundle) + "\\n" + tail\n    )\n    compile(code, "planarpush_cell", "exec")\n    nb = dict(\n        nbformat=4,\n        nbformat_minor=4,\n        metadata={\n            "kernelspec": dict(name="python3", display_name="Python 3", language="python"),\n            "colab": {"name": "PlanarPush.ipynb"},\n        },\n        cells=[\n            dict(\n                cell_type="code",\n                metadata={},\n                source=code.splitlines(True),\n                execution_count=None,\n                outputs=[],\n            )\n        ],\n    )\n    (ROOT / "PlanarPush.ipynb").write_bytes(\n        (json.dumps(nb, indent=1, ensure_ascii=False) + "\\n").encode("utf-8")\n    )\n\n\nif __name__ == "__main__":\n    build()\n'}
(root/'planarpush.py').write_bytes(SOURCE.encode('utf-8'))
for name,contents in ASSETS.items():
    dst=root/name
    dst.parent.mkdir(exist_ok=True,parents=True)
    dst.write_bytes(contents.encode('utf-8'))
subprocess.run([sys.executable,str(root/'tools/build_notebook.py')],check=True)
print('Preparing an isolated Python 3.11 runtime and binary wheels...', flush=True)
packages=root/'installer'
subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','-q','--target',str(packages),'uv==0.14.0'],check=True)
uv=str(packages/'bin'/'uv')
env=dict(os.environ,PYTHONPATH='',PYTHONNOUSERSITE='1',MPLBACKEND='Agg',PYTHONUTF8='1',UV_LINK_MODE='copy')
subprocess.run([uv,'venv','--python','3.11.18',str(root/'runtime')],check=True,env=env)
python=str(root/'runtime'/'bin'/'python')
subprocess.run([uv,'pip','install','--only-binary',':all:','--python',python,'-r',str(root/'requirements.txt')],check=True,env=env)
subprocess.run([python,'-m','unittest','discover','-s','tests','-v'],cwd=root,check=True,env=env)
cmd=[python,'-u',str(root/'planarpush.py'),'--mode',MODE,'--work',str(work),'--workers',str(WORKERS)]
with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,text=True) as proc:
    try:
        for line in proc.stdout:
            print(line,end='',flush=True)
    except KeyboardInterrupt:
        proc.terminate()
        raise
    if proc.wait():raise RuntimeError('See simulation log above. Rerun this cell to resume.')
archive=work/f'PlanarPush_{MODE}.zip'
with zipfile.ZipFile(archive) as z:
    summary=json.loads(z.read('PlanarPush/results/manifest.json'))
    print('Completed',summary['episodes'],'episodes |',summary['test_pushes'],'test pushes')
    if summary['transfer_episodes']:print(z.read('PlanarPush/results/transfer/REPORT.md').decode())
    if summary['steps_with_start_overlap']:print('Review initial overlaps in checks.csv and transfer/checks.csv.')
    if summary['historical_mismatches']:print('Review results/regression.csv before reporting results.')
try:
    from google.colab import files
except ImportError:
    print('Saved',archive)
else:
    files.download(str(archive))
