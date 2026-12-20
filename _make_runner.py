"""Regenerate _v3_run_seed.py from main_v3_freeze.py.

The generated runner exposes SEED / TIME_SCALE / OUT_DIR environment variables
(see README "Reproducing the multi-seed experiment").  Run from anywhere:

    python _make_runner.py

Writes _v3_run_seed.py next to this script.
"""
import os

SRC_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(SRC_DIR, "main_v3_freeze.py"), encoding="utf-8") as f:
    src = f.read()

header = (
    'import os as _os\n'
    'import sys as _sys\n'
    '_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))\n'
    '_TS   = float(_os.environ.get("TIME_SCALE", "1.0"))\n'
    '_SEED = int(_os.environ.get("SEED", "42"))\n'
    '_OUT  = _os.environ.get("OUT_DIR", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "out"))\n'
)
src = header + src

REPLACEMENTS = [
    ("dp1_time = 1200 if is_small else (5400 if is_medium else 5400)",
     "dp1_time = int((1200 if is_small else (5400 if is_medium else 5400)) * _TS)"),
    ("dp2_time = 600 if is_small else (1800 if is_medium else 1800)",
     "dp2_time = int((600 if is_small else (1800 if is_medium else 1800)) * _TS)"),
    ("dp3_time = 300 if is_small else (900 if is_medium else 900)",
     "dp3_time = int((300 if is_small else (900 if is_medium else 900)) * _TS)"),
    ("dp = WindowDP(bm, device=device, greedy_only=False, gpu_tracker=gpu_tracker,\n"
     "                      sa_enabled=True, use_centroid_guidance=True)",
     "dp = WindowDP(bm, device=device, greedy_only=False, gpu_tracker=gpu_tracker,\n"
     "                      sa_enabled=True, use_centroid_guidance=True, seed=_SEED)"),
    ("dp2 = WindowDP(bm, device=device, greedy_only=False, gpu_tracker=gpu_tracker,\n"
     "                       sa_enabled=True, use_centroid_guidance=True)",
     "dp2 = WindowDP(bm, device=device, greedy_only=False, gpu_tracker=gpu_tracker,\n"
     "                       sa_enabled=True, use_centroid_guidance=True, seed=_SEED+1)"),
    ("dp3 = WindowDP(bm, device=device, greedy_only=False, gpu_tracker=gpu_tracker,\n"
     "                       sa_enabled=True, use_centroid_guidance=True)",
     "dp3 = WindowDP(bm, device=device, greedy_only=False, gpu_tracker=gpu_tracker,\n"
     "                       sa_enabled=True, use_centroid_guidance=True, seed=_SEED+2)"),
    ('output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")',
     "output_dir = _OUT"),
]

for old, new in REPLACEMENTS:
    assert old in src, "NOT FOUND: " + old[:70]
    src = src.replace(old, new)

out_path = os.path.join(SRC_DIR, "_v3_run_seed.py")
with open(out_path, "w", encoding="utf-8") as f:
    f.write(src)

print("OK: %s generated, %d patches applied" % (out_path, len(REPLACEMENTS)))
