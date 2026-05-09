"""
inline_script.py — In-situ analysis script for the oct-AMR example.

This script is called by libyt after every yt_commit() cycle.  It creates a
proper yt Dataset from libyt's in-memory oct data using ``LibytOctDataset``,
then produces a ``yt.SlicePlot`` for every field — exactly as a post-processing
script would, with just two lines of change from the on-disk workflow.

Data layout provided by libyt after yt_commit()
-------------------------------------------------
  libyt.oct_grids      — dict: "level", "pos", "block_dimensions",
                         "num_leaves_local", "num_leaves_total"
  libyt.oct_data       — zero-copy strided ndarray, shape (n_local, N_VARS, NML)
                         strides: (N_VARS*NML*8, NML*8, 8) bytes
  libyt.oct_field_list — dict mapping field_name -> var_index
  libyt.param_yt       — dict: "current_time", "domain_left_edge", ...

Dependencies
------------
  yt_libyt_oct must be installed (e.g. ``pip install -e python/yt_libyt_oct``).
  If yt is installed in a separate venv, point ``_YT_VENV`` and ``_YT_SRC``
  below to those paths.
"""
import os
import sys
import site

# ── Python path setup (edit these paths to match your installation) ───────────
# These are needed when yt lives in a venv separate from the Python interpreter
# that libyt embeds.  ``site.addsitedir`` is required (not ``sys.path.insert``)
# so that editable-install ``.pth`` files are processed.
_YT_VENV = "/home/cphyc/Documents/prog/yt/venv/lib/python3.14/site-packages"
_YT_SRC  = "/home/cphyc/Documents/prog/yt"
site.addsitedir(_YT_VENV)
if _YT_SRC not in sys.path:
    sys.path.insert(0, _YT_SRC)

import matplotlib
matplotlib.use("Agg")

import yt
from yt_libyt_oct import LibytOctDataset

yt.set_log_level("warning")

_step = 0


def yt_inline():
    """Called by libyt at each output snapshot."""
    global _step

    import libyt

    grids    = libyt.oct_grids
    n_leaves = grids["num_leaves_local"]

    import numpy as np
    levels = np.asarray(grids["level"])
    print(
        f"[libyt] step={_step}  n_leaves={n_leaves}  "
        f"levels={sorted(set(levels.tolist()))}"
    )

    # ── Build a yt Dataset from libyt's in-memory oct data ───────────────────
    # This is the two-line change from a post-processing script:
    #   Before:  ds = yt.load("snapshot.hdf5")
    #   After:   ds = LibytOctDataset()
    ds = LibytOctDataset()

    # ── Slice plot for every field ────────────────────────────────────────────
    for field_name in libyt.oct_field_list:
        field = ("libyt", field_name)
        p = yt.SlicePlot(ds, "z", field)
        p.annotate_grids()      # overlay AMR block boundaries
        fname = f"slice_{field_name}_step{_step:04d}.png"
        p.save(fname)
        print(f"[libyt]   → {os.path.abspath(fname)}")

    _step += 1
    print("[libyt] yt_inline() complete\n")

import yt
from yt_libyt_oct import LibytOctDataset

yt.set_log_level("warning")

_step = 0


def yt_inline():
    """Called by libyt at each output snapshot."""
    global _step

    import libyt

    grids    = libyt.oct_grids
    n_leaves = grids["num_leaves_local"]

    import numpy as np
    levels = np.asarray(grids["level"])
    print(
        f"[libyt] step={_step}  n_leaves={n_leaves}  "
        f"levels={sorted(set(levels.tolist()))}"
    )

    # ── Build a yt Dataset from libyt's in-memory oct data ───────────────────
    # This is the two-line change from a post-processing script:
    #   Before:  ds = yt.load("snapshot.hdf5")
    #   After:   ds = LibytOctDataset()
    ds = LibytOctDataset()

    # ── Slice plot for every field ────────────────────────────────────────────
    for field_name in libyt.oct_field_list:
        field = ("libyt", field_name)
        p = yt.SlicePlot(ds, "z", field)
        p.annotate_grids()      # overlay AMR block boundaries
        fname = f"slice_{field_name}_step{_step:04d}.png"
        p.save(fname)
        print(f"[libyt]   → {os.path.abspath(fname)}")

    _step += 1
    print("[libyt] yt_inline() complete\n")
