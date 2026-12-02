"""Drop ~/.local site-packages from sys.path so conda env packages win.

Must be imported BEFORE ``torch`` / ``torchvision``.

Why: pip --user installs under ~/.local are prepended to sys.path and can
shadow conda env packages (seen: torch 2.11 from ~/.local covering deco_wm's
torch 2.10 + breaking torchcodec ABI).

Also prepends repo ``.vendor/`` for small deps that live only in user-site
(e.g. ``mpmath``) so conda torchvision can import after isolation.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _repo_vendor_dir() -> Path:
    return Path(__file__).resolve().parents[1] / ".vendor"


def block_user_site() -> list[str]:
    """Remove user-site paths from ``sys.path``. Returns removed entries."""
    os.environ["PYTHONNOUSERSITE"] = "1"

    user_sites: set[str] = set()
    try:
        import site

        us = site.getusersitepackages()
        if isinstance(us, (list, tuple)):
            user_sites.update(map(str, us))
        elif us:
            user_sites.add(str(us))
    except Exception:
        pass

    # Common explicit location even if site module is weird.
    home = os.path.expanduser("~")
    user_sites.add(
        os.path.join(
            home,
            ".local",
            "lib",
            f"python{sys.version_info.major}.{sys.version_info.minor}",
            "site-packages",
        )
    )

    removed: list[str] = []
    kept: list[str] = []
    for p in sys.path:
        ps = str(p)
        norm = ps.replace("\\", "/")
        drop = False
        if ps in user_sites:
            drop = True
        elif "/.local/lib/python" in norm and norm.rstrip("/").endswith("site-packages"):
            drop = True
        if drop:
            removed.append(ps)
        else:
            kept.append(ps)
    sys.path[:] = kept

    vendor = _repo_vendor_dir()
    if vendor.is_dir():
        v = str(vendor)
        if v in sys.path:
            sys.path.remove(v)
        sys.path.insert(0, v)
    return removed


# Apply on import for convenience: `import utils.block_user_site  # noqa: F401`
_REMOVED = block_user_site()
