# PyPlacer — Adaptive Scale-Aware Post-Processing Refinement for FPGA Placement

Post-placement refinement framework built on top of
[DREAMPlaceFPGA](https://github.com/limitmhw/DREAMPlaceFPGA).
It takes DREAMPlaceFPGA's legalized output as the initial solution and improves
weighted HPWL by an adaptive, scale-dependent strategy.

**Result: 25.9% HPWL reduction on ISPD 2016 FPGA-example1 over the DREAMPlaceFPGA
baseline** (mean over five random seeds, best-so-far selection), with all outputs
verified fully legal.

---

## Key results

All numbers are measured with the **same weighted-HPWL metric** ($w_x = 0.7$,
$w_y = 1.2$) applied to both the baseline and our output. The baseline is obtained
by loading DREAMPlaceFPGA's own final placement and recomputing HPWL with the
identical code path — **not** by quoting published figures.

| Benchmark | Instances | Movable | DREAMPlaceFPGA | PyPlacer | Improvement | Runtime |
|---|---:|---:|---:|---:|---:|---:|
| FPGA-example1 | 3,336 | 3,264 | 10,978 | **8,136 $\pm$ 31** | **25.9%** | 2,613 s |
| FPGA-example2 | 542,239 | 541,783 | 2,891,948 | **2,723,751** | 5.8% | 3,427 s |
| FPGA-example3 | 427,800 | 427,194 | 7,766,552 | **7,657,977** | 1.4% | 4,532 s |
| FPGA-example4 | 844,184 | 843,578 | 8,174,005 | **7,852,122** | 3.9% | 6,890 s |

Runtimes are wall-clock for the refinement stage only (the GP+LG input is loaded
from disk). On the Stage B benchmarks (example2–4) they stay below the configured
8,100 s DP budget because the batched search converges and triggers early stopping;
example1 runs the Stage A schedule (1,200 + 600 + 300 s DP rounds plus three swap
passes), which it uses in full.

**Setup**: single NVIDIA P102-100 (10.7 GB) GPU, Python 3.11, PyTorch 2.8.0+cu128 (CUDA 12.8).

### The final DP round consistently degrades the solution

In **all five** random-seed runs, the third detailed-placement round made the
placement *worse* than its input (by 6–99 HPWL: 8,112→8,169, 8,125→8,209,
8,151→8,250, 8,183→8,265, 8,110→8,116). We therefore return the **best-so-far**
placement rather than the last one (`_v3_run_best.py`). This costs nothing in
runtime and, within the same five runs:

- improves the mean from 8,202 ± 61 (25.3%) to **8,136 ± 31 (25.9%)**
- halves the seed-to-seed spread (±0.55 → ±0.28 percentage points)

(A separate five-seed batch run with the last-round runner gives 8,201 ± 53 — the
same distribution within run-to-run noise.) The same pattern is likely present in
other multi-round refinement flows.

### Why the baseline is re-measured

Directional weights matter. On FPGA-example1, a commonly cited baseline figure is
13,562; re-measuring DREAMPlaceFPGA's own output with the same metric gives
**10,978** — a 19% difference. Quoting the published number would inflate the
apparent gain from 25.9% to 40.0%. We therefore recompute the baseline in-repo.

### Quality–runtime trade-off

Refinement is strongly front-loaded. On FPGA-example1, the best-so-far HPWL against
cumulative runtime of a single run (extracted from its per-iteration log):

| Time (s) | HPWL | Improvement |
|---:|---:|---:|
| 0 | 10,978 | 0.0% |
| 151 | 10,523 | 4.1% |
| 318 | 8,419 | 23.3% |
| 633 | 8,381 | 23.7% |
| 1,523 | 8,248 | 24.9% |
| 2,311 | 8,142 | 25.8% |
| 2,610 | 8,142 | 25.8% |

**90% of the total gain is obtained within the first 12% of the runtime.** The last
DP round of this run ended at 8,210, so the table reports the best-so-far envelope
(8,142); the five-seed mean is 25.9% (see above).

![Quality-runtime trade-off on FPGA-example1 and per-benchmark improvement](assets/quality_runtime.png)

---

## Method

```
DREAMPlaceFPGA (GP + Legalization)
              │
              ▼
        size: N_m < 50K ?
         ╱            ╲
    Stage A          Stage B
  (small circuit)  (large circuit)
  multi-round SA   GPU-batched DP
  + window DP      (PyTorch scatter_reduce)
  T0: 2.0→1.0→0.5  DSP/BRAM/IO swap
```

- **Stage A** ($N_m <$ 50K): three simulated-annealing rounds with descending
  initial temperatures, each followed by window-based detailed placement.
  Full-instance swaps are allowed because the search space stays tractable.
- **Stage B** ($N_m \ge$ 50K): `GPUBatchDP` evaluates $10^4$–$10^5$ candidate
  moves and swaps in a single GPU pass using `torch.scatter_reduce`, then commits
  the most profitable 1–5%. 18–30$\times$ faster than the CPU implementation.

---

## Requirements

- Python 3.11+
- PyTorch 2.8.0+ (CUDA recommended)
- NumPy
- Numba (`pip install -r requirements.txt` covers the three above)
- DREAMPlaceFPGA, for GP+LG initial solutions
- ISPD 2016 FPGA placement benchmarks (`FPGA-example1` ... `FPGA-example4`)

---

## Paths and environment variables

All machine-specific paths from the original experiment were removed; the old
`D:\` values remain only as fallbacks. Override them with:

| Variable | Used by | Meaning | Default |
|---|---|---|---|
| `PYPLACER_BENCHMARKS` | all entry points | directory holding `FPGA-example1/` ... `FPGA-example4/` | `./benchmarks` next to the script |
| `DPFPGA_ROOT` | `main_v39.py` (imports + GP/LG) | DREAMPlaceFPGA(-local) checkout with compiled ops | original author path |
| `DPFPGA_MAIN` | `main_v39.py` (optional `legalize_cpp` op) | secondary DREAMPlaceFPGA checkout | original author path |
| `SEED` | `_v3_run_seed.py`, `_v3_run_best.py` | base seed (rounds use `SEED`, `SEED+1`, `SEED+2`) | `42` |
| `TIME_SCALE` | `_v3_run_seed.py`, `_v3_run_best.py` | scales the per-round time budgets | `1.0` |
| `OUT_DIR` | `_v3_run_seed.py`, `_v3_run_best.py` | output directory | `./out` (`./out_best` for the best-so-far runner) |

---

## Quick start

```bash
pip install -r requirements.txt

# 0. Point the code at your benchmark copy (or place the four dirs in ./benchmarks)
export PYPLACER_BENCHMARKS=/path/to/sample_ispd2016_benchmarks
# Only needed if the script should run DREAMPlaceFPGA GP+LG itself:
export DPFPGA_ROOT=/path/to/DREAMPlaceFPGA-local

# 1. Produce (or reuse) DREAMPlaceFPGA's legalized placement
#    Outputs: DREAMPlaceFPGA-local/results/FPGA-example1.final.pl

# 2. Run refinement (defaults: seed=42, full time budget)
export CUDA_VISIBLE_DEVICES=0
python main_v3_freeze.py --dpfpga FPGA-example1

# Run all four benchmarks
python main_v3_freeze.py --dpfpga
```

### Reproducing the multi-seed experiment

The released runner exposes seed and time-budget control via environment
variables (the original release hard-coded both):

```bash
export SEED=42         # WindowDP rounds use SEED, SEED+1, SEED+2
export TIME_SCALE=1.0  # scales the 1200/600/300 s (small) or 5400/1800/900 s (large) budgets
export OUT_DIR=./out/seed_42
python _v3_run_seed.py --dpfpga FPGA-example1
```

Five seeds (42–46) on FPGA-example1 give
8,233 / 8,177 / 8,169 / 8,279 / 8,149 → **8,201 $\pm$ 53**.

---

## Legality

Every refined placement is verified exhaustively:

| Check | example1 | example2 | example3 | example4 |
|---|:--:|:--:|:--:|:--:|
| Out-of-bound | 0 | 0 | 0 | 0 |
| Site-type mismatch | 0 | 0 | 0 | 0 |
| Sites over capacity | 0 | 0 | 0 | 0 |

The DREAMPlaceFPGA inputs pass the same check, confirming the checker is not
vacuously permissive.

---

## Repository layout

```
benchmark.py          ISPD 2016 benchmark parser + weighted HPWL
global_placement.py   ePlace-style global placement (legacy path)
legalization.py       Legalization routines
main_v39.py           Core modules: WindowDP, GPUBatchDP, GPUHPWLTracker
main_v3_freeze.py     Main entry point (V3 freeze)
main_v41.py           GPUBatchDP implementation
_v3_run_seed.py       Parameterised runner (seed / time-scale / output dir)
_v3_run_best.py       Same runner + best-so-far fallback (returns best DP round)
_make_runner.py       Regenerates _v3_run_seed.py from main_v3_freeze.py
assets/               Figures used in this README
requirements.txt      Python dependencies
```

---

## Citation

```bibtex
@misc{li2026pyplacer,
  title  = {Adaptive Scale-Aware Post-Processing Refinement for FPGA Placement},
  author = {Li, Yanze},
  year   = {2026},
  note   = {Preprint}
}
```

---

## License

MIT License.

## Acknowledgements

Built on [DREAMPlaceFPGA](https://github.com/limitmhw/DREAMPlaceFPGA) and evaluated
on the [ISPD 2016 FPGA Placement Contest](https://www.ispd.cc/contests/16/)
benchmarks.
