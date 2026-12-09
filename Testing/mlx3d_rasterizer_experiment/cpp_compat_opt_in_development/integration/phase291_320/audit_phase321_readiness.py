"""CPU checks for segmented reduction addresses and isolated package discovery."""

from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import run_phase229_training_install as builder
import run_phase259_practical_install as prior

ROOT = Path(__file__).resolve().parents[5]
CANDIDATE = "training/deterministic_shape.py"
MODULE = "mlx_gs.training.deterministic_shape"
FIELDS = 17
MAX_INTERACTIONS = 2_000_000
MAX_POINTS = 100_000
MAX_TILES = 4096

PROBE = """
import importlib.util
import json
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
modules = [name for name in sys.argv[2:]]
origins = {}
for name in modules:
    spec = importlib.util.find_spec(name)
    if spec and not Path(spec.origin).is_relative_to(sys.argv[1]):
        raise AssertionError("Module resolved from outside the isolated install")
    origins[name] = str(Path(spec.origin).relative_to(sys.argv[1])) if spec else None
assert not any(key == "mlx" or key.startswith("mlx.") for key in sys.modules)
assert all(name not in sys.modules for name in modules)
print(json.dumps(origins))
"""


def package_discovery():
    with TemporaryDirectory(prefix="splat-phase321-package-audit-") as path:
        root = Path(path)
        original = prior.build(root)
        next_name = "splat_apple_deterministic_shape-0.3.0.dev321"
        next_metadata = prior.METADATA.replace("splat-apple-practical-training", "splat-apple-deterministic-shape")
        next_metadata = next_metadata.replace("0.2.0.dev259", "0.3.0.dev321")
        with patch.multiple(builder, FILES=(*prior.FILES, CANDIDATE), PACKAGE=next_name, METADATA=next_metadata):
            derived = builder.build(root)

        result = {}
        for label, wheel in (("historical_inventory", original), ("private_candidate_inventory", derived)):
            location = root / label
            subprocess.run([sys.executable, "-m", "pip", "--isolated", "install",
                            "--disable-pip-version-check", "--no-index", "--no-deps",
                            "--target", str(location), str(wheel)], cwd=root, check=True, capture_output=True,
                           text=True)
            process = subprocess.run([sys.executable, "-I", "-S", "-c", PROBE,
                                      str(location), "mlx_gs.training.practical_session", MODULE],
                                     cwd=root, check=True, capture_output=True, text=True)
            entry = json.loads(process.stdout)
            if label == "private_candidate_inventory":
                relative = entry[MODULE]
                assert relative == "mlx_gs/" + CANDIDATE
                assert (location / relative).read_bytes() == (ROOT / relative).read_bytes()
            else:
                assert entry[MODULE] is None
            assert entry["mlx_gs.training.practical_session"] == "mlx_gs/training/practical_session.py"
            result[label] = dict(wheel=wheel.name, sha256=sha256(wheel.read_bytes()).hexdigest(),
                                 module_origins=entry, imported_mlx=False)
        return result


def segmented_reduction(ids, partials, count):
    key = (ids.astype(np.uint64) << 32) | np.arange(len(ids), dtype=np.uint64)
    order = np.argsort(key)
    expected = np.zeros((count, FIELDS), dtype=np.float32)
    measured = np.zeros_like(expected)
    for slot, gaussian in enumerate(ids):
        expected[gaussian] += partials[slot]
    # Index arithmetic mirrors the Metal search and writes. The independent
    # expected update above visits each original tile-list row once in order.
    for index in range(count * FIELDS):
        gaussian, field = divmod(index, FIELDS)
        first, last = 0, len(ids)
        while first < last:
            middle = first + (last - first) // 2
            if ids[order[middle]] < gaussian:
                first = middle + 1
            else:
                last = middle
        value = np.float32(0)
        for j in range(first, len(ids)):
            if ids[order[j]] != gaussian:
                break
            value += partials[order[j], field]
        measured.flat[index] = value
    assert measured.tobytes() == expected.tobytes()
    return measured


def reduction_checks():
    ids = np.array([4, 1, 4, 0, 4, 4, 6, 1], dtype=np.int32)
    partials = np.arange(len(ids)*FIELDS, dtype=np.float32).reshape(-1, FIELDS)
    partials[ids == 4, 0] = [1e20, 1, -1e20, 3]
    checked = segmented_reduction(ids, partials, 8)
    assert checked[4, 0] == 3
    assert not checked[[2, 3, 5, 7]].any()
    empty = segmented_reduction(ids[:0], partials[:0], 8)
    assert not empty.any()
    max_raw_count = MAX_POINTS * MAX_TILES
    max_partial_index = MAX_INTERACTIONS * FIELDS - 1
    max_result_index = MAX_POINTS * FIELDS - 1
    max_grid_thread = MAX_TILES * 256 - 1
    assert max(max_raw_count, max_partial_index, max_result_index, max_grid_thread) < 2**31
    return dict(checked_sparse_fields=checked.size, checked_empty_fields=empty.size,
                largest_pre_cap_prefix=max_raw_count, largest_partial_index=max_partial_index,
                largest_result_index=max_result_index, largest_group_grid_thread=max_grid_thread,
                accumulation_order_witness=float(checked[4, 0]))


def stable_sort_contract():
    version = metadata.distribution("mlx")
    stub = Path(version.locate_file("mlx/core/__init__.pyi"))
    start = stub.read_text(encoding="utf8").split("def argsort(", maxsplit=1)[1]
    start = start.split("\ndef ", maxsplit=1)[0]
    expected = "The sort is stable, meaning equal elements preserve their relative\n    order."
    assert expected in start
    assert "uint32" in start
    return dict(mlx_version=version.version, stable_equals_preserve_input_order=True, indices_dtype="uint32")


if __name__ == "__main__":
    print(json.dumps(dict(package=package_discovery(), reduction=reduction_checks(),
                          argsort=stable_sort_contract()), indent=2, allow_nan=False))
