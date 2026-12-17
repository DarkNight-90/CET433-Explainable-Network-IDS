"""Qualify the local runtime with test-owned serialization and inference fixtures."""

from importlib import import_module
from importlib.metadata import distributions
import io
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import warnings

from environment_smoke import MODULES, platform_supported, serialization_smoke
from m03_validation_audit import LOCK_SHA, file_digest


def qualify(lock, pins):
    # Report all failed checks, including package absence on an unqualified runtime.
    def normalized(name):
        return re.sub(r"[-_.]+", "-", name).lower()

    installed = {normalized(dist.metadata["Name"]): dist.version for dist in distributions()}
    uv = shutil.which("uv")
    check = subprocess.run(
        [uv, "--no-config", "pip", "check", "--python", sys.executable, "--no-cache"],
        capture_output=True, text=True, check=False,
    ) if uv else None
    checks = {
        "exact_interpreter": platform.python_version() == "3.13.18",
        "supported_platform": platform_supported(),
        "isolated_interpreter": (sys.prefix != sys.base_prefix and bool(sys.flags.ignore_environment)
                                 and bool(sys.flags.no_user_site) and bool(sys.flags.safe_path)),
        "lock_verified": file_digest(lock) == LOCK_SHA,
        "locked_versions": all(installed.get(name) == pin for name, pin in pins.items()),
        "dependencies_consistent": check is not None and check.returncode == 0,
    }
    errors = {}
    fixture_warnings = []
    # Skip importing a mismatched stack while still recording why qualification failed.
    if checks["locked_versions"]:
        for package, module in MODULES.items():
            try:
                import_module(module)
            except Exception as exc:
                errors[package] = f"{type(exc).__name__}: {exc}"
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                serialization_smoke()
                fixture_smoke()
            fixture_warnings = [f"{item.category.__name__}: {item.message}" for item in caught]
        except Exception as exc:
            errors["serialization_fixture"] = f"{type(exc).__name__}: {exc}"
    checks["imports"] = checks["locked_versions"] and not (set(MODULES) & errors.keys())
    checks["serialization_fixture"] = checks["imports"] and "serialization_fixture" not in errors
    backend = sys.modules["matplotlib"].get_backend() if "matplotlib" in sys.modules else None
    checks["headless_backend"] = str(backend).lower() == "agg"
    return {
        "status": "qualified" if all(checks.values()) else "failed", "checks": checks,
        "python": platform.python_version(), "interpreter": sys.executable, "prefix": sys.prefix,
        "base_prefix": sys.base_prefix, "interpreter_sha256": file_digest(Path(sys.executable).resolve()),
        "platform": platform.platform(), "libc": platform.libc_ver(), "backend": backend,
        "lock_sha256": file_digest(lock), "expected_packages": pins,
        "installed_packages": {name: installed.get(name) for name in pins},
        "additional_packages": {name: installed[name] for name in sorted(installed.keys() - pins.keys())},
        "dependency_check": {"returncode": check.returncode, "output": check.stdout + check.stderr} if check else None,
        "errors": errors, "fixture_warnings": fixture_warnings,
    }


def fixture_smoke():
    import joblib
    from lightgbm import Booster
    import numpy as np
    import pandas as pd
    import shap

    # A hand-authored constant native booster and array test the ABI without fitting.
    text = """tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=0
objective=binary sigmoid:1
feature_names=x
feature_infos=none
tree_sizes=\n\nend of trees\n"""
    booster = Booster(model_str=text)
    payload = {"booster": booster, "array": np.arange(4, dtype=np.float64)}
    out = io.BytesIO()
    joblib.dump(payload, out)
    restored = joblib.load(io.BytesIO(out.getvalue()))
    np.testing.assert_array_equal(restored["array"], payload["array"])
    predictions = restored["booster"].predict(pd.DataFrame({"x": [0., 1.]}), num_threads=1)
    # The binary objective maps the empty ensemble's zero margin to 0.5.
    np.testing.assert_array_equal(predictions, np.array([0.5, 0.5]))
    explanation = shap.Explanation(values=restored["array"], base_values=0.0)
    np.testing.assert_array_equal(explanation.values, payload["array"])
