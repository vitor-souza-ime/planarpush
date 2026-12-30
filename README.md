# PlanarPush

**When should a robot stop pushing?** PlanarPush compares six stopping and planning policies in MuJoCo and PyBullet. The controller receives a noisy pose after each push. An independent evaluator checks whether the true root mean square displacement of the four labeled corners is at most **2 mm**. Each episode allows up to six pushes.

[Download the experiment and results](./PlanarPush_full.zip) · [View the one-cell Colab script](./main.py)

## Choose a starting point

| Goal | Start here |
| --- | --- |
| Inspect the published run | Download `PlanarPush_full.zip` and extract it. The project directory is `PlanarPush/`. |
| Check the main numbers on CPU | Run the Python snippet below inside the extracted directory. It uses only the standard library. |
| Repeat the experiment in Google Colab | Open the extracted `PlanarPush.ipynb` or paste the entire contents of `main.py` into one cell. |
| Inspect the design and run locally | Read `PlanarPush/PROTOCOL.md` and use the pinned dependencies in `PlanarPush/requirements.txt`. |

The repository root contains the Colab launcher and the original full-run archive. The launcher embeds the same simulator source as the archive. The manuscript distribution is referred to as **v0**. The recorded simulator build is **2.0.0**. The paths below are relative to the extracted `PlanarPush/` directory unless stated otherwise.

## What the experiment found

The complete run contains **37,800 episodes** across **2,100 distinct task keys**, with 178,983 executed pushes and 206,093 recorded decisions. A separate prediction library used 2,700 pushes. The first six blocks account for 19,800 episodes. The transfer block reuses **300 tasks** across two engines, five observation conditions and six policies, yielding 18,000 episodes. Treat the task as the independent unit for a paired transfer comparison.

### Gaussian transfer condition

Each row describes 300 tasks. F2.00 and F1.25 stop at measured corner errors of 2.00 and 1.25 mm. Prob95 uses a model probability threshold of 0.95. All three use the same lookahead planner.

| Engine | Rule | Failures | Mean final error (mm) | Mean pushes | Within tolerance after push 5 | Within tolerance at the end |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MuJoCo | F2.00 | 25 | 0.9838 | 4.477 | 230 | 275 |
| MuJoCo | F1.25 | 1 | 0.8016 | 5.023 | 208 | 299 |
| MuJoCo | Prob95 | 1 | 0.8036 | 5.073 | 203 | 299 |
| PyBullet | F2.00 | 35 | 1.1272 | 4.573 | 207 | 265 |
| PyBullet | F1.25 | 5 | 0.9622 | 5.217 | 179 | 295 |
| PyBullet | Prob95 | 5 | 0.9518 | 5.283 | 172 | 295 |

**Primary comparison.** In MuJoCo with Gaussian noise, Prob95 minus F1.25 changed mean final error by +0.00200 mm (95% paired bootstrap interval −0.00679 to +0.01096 mm). Prob95 used 0.050 more pushes per task. Both rules failed on the same task. These observations establish neither superiority nor equivalence.

**Exploratory trajectory analysis.** For each push index, carry the final pose forward if the task ended earlier. F2.00 had more placements within tolerance at step five. Prob95 led after step six. Among the tasks where Prob95 succeeded and F2.00 failed, 15 of 24 in MuJoCo and 22 of 30 in PyBullet were still outside tolerance for Prob95 after step five. A controller designed for a five-push horizon would plan differently.

**Probability diagnostics.** The score describes the current pose before an action. On Prob95 trajectories, the mean squared difference between `model_probability` and `true_hit` rose from 0.0277 to 0.0350 in MuJoCo and from 0.0251 to 0.0376 in PyBullet when persistent bias was added. The score weights decisions equally. A 0.95 threshold provides no guarantee of physical reliability.

## Check the archived data without running the simulators

The SHA-256 digest of the original `PlanarPush_full.zip` is `d6b1fd17cd92af3b72c3c0b1c981cd143331b4d4246b50f007304b5c31ce202d`. Check this file before extraction with `sha256sum PlanarPush_full.zip` on Linux or `Get-FileHash PlanarPush_full.zip -Algorithm SHA256` in PowerShell.

Run the following Python code from the extracted `PlanarPush/` directory with assertions enabled. It checks the source and result hashes, then reconstructs the Gaussian table and final-stroke recoveries. A sixth decision records the true pose after five pushes. Earlier stops retain their final outcome.

```python
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

root = Path("results")
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

manifest = json.loads((root / "manifest.json").read_text())
assert digest(Path("planarpush.py")) == manifest["source_sha256"]
with (root / "files.csv").open(newline="") as f:
    files = list(csv.DictReader(f))
assert len(files) == 89 and manifest["episodes"] == 37800
for row in files:
    assert digest(root / row["path"]) == row["sha256"], row["path"]

def key(row):
    return row["shape_id"], row["case_id"]

for engine in ("mujoco", "pybullet"):
    folder = root / "transfer" / engine / "normal"
    with (folder / "episodes.csv").open(newline="") as f:
        episodes = list(csv.DictReader(f))
    with gzip.open(folder / "decisions.csv.gz", "rt", newline="") as f:
        fifth = {(r["method"], key(r)): int(r["true_hit"])
                 for r in csv.DictReader(f) if r["decision"] == "6"}
    end, at5, errors = {}, {}, {}
    for method in ("fixed_200", "fixed_125", "prob95"):
        rows = [r for r in episodes if r["method"] == method]
        end[method] = {key(r): int(r["success"]) for r in rows}
        assert len(rows) == len(end[method]) == 300
        at5[method] = {k: fifth.get((method, k), v) for k, v in end[method].items()}
        errors[method] = {key(r): float(r["error_mm"]) for r in rows}
        hits = sum(end[method].values())
        print(engine, method, 300 - hits, round(mean(errors[method].values()), 4),
              round(mean(int(r["pushes"]) for r in rows), 3),
              sum(at5[method].values()), hits)
    wins = [k for k, ok in end["prob95"].items() if ok and not end["fixed_200"][k]]
    print("Recovered on stroke six:", sum(1 - at5["prob95"][k] for k in wins), "of", len(wins))
    print("Paired error difference (mm):", round(mean(
        errors["prob95"][k] - errors["fixed_125"][k] for k in end["prob95"]), 5))
```

## Repeat in Google Colab

1. Select a CPU runtime in [Google Colab](https://colab.research.google.com/). No GPU or renderer is required.
2. Run the single cell. Defaults are `MODE = "full"`, `USE_DRIVE = True` and `WORKERS = 2`. For a quick software check, choose `"smoke"`. Only full mode reproduces the entire study with its original seeds.
3. The launcher installs an isolated Python 3.11.18 environment and binary wheels, runs the tests and starts the simulation. Network access is needed. With Drive enabled, authorize the mount and confirm the working path is `/content/drive/MyDrive/PlanarPush_v2_runs`.
4. To resume, rerun the same cell with the same settings and work directory. Completed batches are reused. Use one process group per directory. Final timing, checks and packaging run again.
5. Save the resulting `PlanarPush_full.zip` separately. A later run in the same directory can reuse that filename. With Drive disabled, copy the archive before the runtime is discarded.

## Local execution

On Linux x86-64 with CPython 3.11, run these commands inside the extracted directory. Use a fresh environment for the pinned wheels.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
python -m unittest discover -s tests -v
python planarpush.py --verify results
python planarpush.py --mode smoke --workers 2 --work .runs/smoke
python planarpush.py --mode full --workers 2 --work .runs/full
```

The full run uses NumPy 2.3.5, SciPy 1.16.3, MuJoCo 3.3.7, PyBullet 3.2.7 and Matplotlib 3.10.8. Recorded planning times reflect serial replay on the original host. Hardware and library differences can change timings and floating-point results.

## Data map and limitations

| Extracted path | Contents |
| --- | --- |
| `PROTOCOL.md` | State, actions, noise, pairing and analysis plan |
| `results/manifest.json`, `results/files.csv` | Environment, source identifier and file hashes |
| `results/checks.csv`, `results/regression.csv` | Historical checks and numerical differences |
| `results/transfer/REPORT.md` | Primary paired estimate and intervals |
| `results/transfer/metrics.csv`, `paired.csv`, `by_shape.csv` | Transfer summaries, paired comparisons and shape-specific metrics |
| `results/transfer/<engine>/<condition>/` | `episodes.csv` and `decisions.csv.gz` with true states, observations, actions and stop reasons |
| `results/figures/` | Original plots and reconstructed MuJoCo poses |

Transfer folders use `mujoco` or `pybullet` and `normal`, `student`, `bias`, `under` or `over`. In the last two conditions the physical measurement noise is held fixed while the supplied scale changes. The same MuJoCo prediction bank is used in both engines.

All 51 historical decision fingerprints matched. Six comparisons exceeded the strict numerical tolerance for the mean error, with differences below 0.000055 mm. Twelve initial overlaps came from the third push of one Student-noise task (shape 0, case 60) across six policies and two engines. The archived results retain this task. The primary Gaussian comparison is unaffected.

This is a simulation study. Physical validation requires a robot, independently measured poses and controlled calibration offsets.
