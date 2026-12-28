"""Check that the environment works before any project code is written.

LightGBM, torch and FAISS each load their own OpenMP threading library.
On a Mac they can lock each other up when used in one process. The fix is
one OpenMP thread whenever all three run together. LightGBM training runs
in a separate process, so it can still use every core.
"""

import faulthandler
import importlib
import os
import platform
import subprocess
import sys

RANDOM_STATE = 42
TIMEOUT_SECONDS = 60
IS_MAC = platform.system() == "Darwin"
PACKAGES = [
    "pandas", "pyarrow", "sklearn", "lightgbm", "torch",
    "sentence_transformers", "faiss", "fastapi", "uvicorn", "pydantic",
    "pydantic_settings", "openai", "streamlit", "httpx", "matplotlib",
]
LIGHTGBM_ALONE = """
import numpy as np
from lightgbm import LGBMClassifier
x = np.random.default_rng(42).random((20000, 50))
y = (x[:, 0] > 0.5).astype(int)
LGBMClassifier(n_estimators=50, random_state=42, verbose=-1).fit(x, y)
"""


def check_lightgbm_alone() -> None:
    """Train LightGBM with default threads in its own process."""
    try:
        subprocess.run(
            [sys.executable, "-c", LIGHTGBM_ALONE],
            check=True, timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        sys.exit("FAIL: LightGBM hangs even on its own.")
    except subprocess.CalledProcessError:
        sys.exit("FAIL: LightGBM crashed. See the error above.")


def check_imports() -> None:
    """Import every package and print its version."""
    for name in PACKAGES:
        module = importlib.import_module(name)
        print(f"  {name:<22} {getattr(module, '__version__', 'ok')}")


def check_ml_libraries_together() -> None:
    """Run a LightGBM fit, a torch multiply and a FAISS search."""
    import faiss
    import numpy as np
    import torch
    from lightgbm import LGBMClassifier

    rng = np.random.default_rng(RANDOM_STATE)
    features = rng.random((500, 16), dtype="float32")
    labels = (features[:, 0] > 0.5).astype(int)

    print("  LightGBM ...", flush=True)
    model = LGBMClassifier(
        n_estimators=10, random_state=RANDOM_STATE, verbose=-1
    )
    model.fit(features, labels)

    print("  torch ...", flush=True)
    tensor = torch.from_numpy(features)
    assert (tensor @ tensor.T).shape == (500, 500)

    print("  FAISS ...", flush=True)
    vectors = features.copy()
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    _, neighbours = index.search(vectors[:5], 1)
    assert neighbours.ravel().tolist() == [0, 1, 2, 3, 4]


def main() -> None:
    """Run all checks. Any failure stops the script with an error."""
    print(f"Python {platform.python_version()} on {platform.platform()}")
    if sys.version_info[:2] != (3, 12):
        sys.exit("FAIL: activate a Python 3.12 venv first.")

    print("LightGBM alone, all cores:", flush=True)
    check_lightgbm_alone()
    print("  ok")

    if IS_MAC:
        # Must be set before the ML libraries are imported.
        os.environ["OMP_NUM_THREADS"] = "1"
    print("Imports:")
    check_imports()

    print("LightGBM + torch + FAISS in one process:", flush=True)
    # If something hangs, show where and exit instead of waiting forever.
    faulthandler.dump_traceback_later(TIMEOUT_SECONDS, exit=True)
    check_ml_libraries_together()
    faulthandler.cancel_dump_traceback_later()
    print("  ok\nENVIRONMENT OK")


if __name__ == "__main__":
    main()
