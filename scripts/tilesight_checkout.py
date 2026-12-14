"""Verify and bind the bundled TileSight package used by the CPU entry points."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


TILESIGHT_COMMIT = "a56c6f3ebf93cd9e199339c22402d47e10c9fbed"
BUNDLED_ROOT = Path(__file__).resolve().parents[1] / "TileSight"
# Git tree of the imported Python package. The parent repo can advance independently.
PACKAGE_TREE = "6c3cfdc7f40cdcd21bcfb1cf06c3948e030a0d3f"
PREVIOUS_UNIFIED_COMMIT = "37a57b4315ae56169097459589340bd9a6b8652d"
SAMPLING_LEGACY_COMMIT = "6e8db90ff51e344d97273f318bbecc47f49f6235"
_bound_checkout: tuple[Path, str] | None = None


def bind_tilesight(root: str | Path, *, sampling: bool = False) -> str:
    """Bind the verified checkout and return the revision actually in use."""
    global _bound_checkout

    root = Path(root).expanduser().resolve()
    package = root / "tilesight"
    required = "modeling/program/sampling.py" if sampling else "tilelang/api.py"
    allowed = (TILESIGHT_COMMIT,)
    if sampling:
        allowed += ("9739de616aef2b4a9f93851195ae6b128492bf07", PREVIOUS_UNIFIED_COMMIT, SAMPLING_LEGACY_COMMIT)
    if not (package / required).is_file():
        raise ValueError("--tilesight-root must point to the pinned TileSight checkout")
    bundled = root == BUNDLED_ROOT.resolve()
    git = ["git", "--no-optional-locks", "-C", str(root)]
    try:
        top, revision = subprocess.check_output(
            [*git, "rev-parse", "--show-toplevel", "HEAD:TileSight/tilesight" if bundled else "HEAD"], text=True, stderr=subprocess.PIPE
        ).splitlines()
        status = subprocess.check_output(
            [*git, "status", "--porcelain", "--untracked-files=all", "--", "tilesight"],
            text=True,
            stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("Cannot verify the TileSight checkout with Git") from error
    if bundled:
        if Path(top).resolve() != root.parent or revision != PACKAGE_TREE:
            raise ValueError("The bundled TileSight package does not match its pinned source tree")
        revision = TILESIGHT_COMMIT
    elif Path(top).resolve() != root:
        raise ValueError(f"--tilesight-root must be the TileSight Git checkout root, found {top}")
    if revision not in allowed:
        raise ValueError(f"Expected TileSight {' or '.join(allowed)}, found {revision}")
    if status:
        raise ValueError("The pinned TileSight source must be clean")

    loaded = [module for name, module in tuple(sys.modules.items())
              if name == "tilesight" or name.startswith("tilesight.")]
    binding = (root, revision)
    for module in loaded:
        source = getattr(module, "__file__", None)
        if source is None or not Path(source).resolve().is_relative_to(package):
            if sampling:
                raise ValueError("Run sampling analysis in a process without the bundled legacy TileSight")
            raise ValueError(
                "A different TileSight package is already loaded. Run the analysis in a fresh process."
            )
    if loaded and _bound_checkout != binding:
        raise ValueError(
            "TileSight is already loaded without this verified checkout and revision. "
            "Run the analysis in a fresh process."
        )
    if not sys.path or sys.path[0] != str(root):
        sys.path.insert(0, str(root))
    _bound_checkout = binding
    return revision
