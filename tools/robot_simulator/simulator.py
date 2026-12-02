"""Drive https://viewer.robotsfan.com/ via Playwright to visualize URDF joint states."""

from __future__ import annotations

import base64
import mimetypes
import warnings
from pathlib import Path
from typing import Sequence

DEFAULT_VIEWER_URL = "https://viewer.robotsfan.com/"

_ASSET_SUFFIXES = {
    ".urdf",
    ".xacro",
    ".xml",
    ".mjcf",
    ".stl",
    ".dae",
    ".obj",
    ".mtl",
    ".glb",
    ".gltf",
    ".ply",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tga",
    ".gif",
    ".bin",
}


def _guess_mime(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if mime:
        return mime
    suffix = path.suffix.lower()
    if suffix in {".urdf", ".xacro", ".xml", ".mjcf"}:
        return "application/xml"
    if suffix == ".stl":
        return "model/stl"
    if suffix == ".dae":
        return "model/vnd.collada+xml"
    return "application/octet-stream"


def _collect_asset_files(mesh_root: Path) -> list[tuple[str, Path]]:
    """Return (posix-relative-path, absolute-path) under mesh_root."""
    root = mesh_root.resolve()
    collected: list[tuple[str, Path]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in _ASSET_SUFFIXES:
            continue
        rel = path.relative_to(root).as_posix()
        collected.append((rel, path))
    return collected


class RobotSimulator:
    """Open Robot Viewer, load a URDF, and set joint angles via ``step``."""

    def __init__(
        self,
        urdf_path: str | Path,
        *,
        url: str = DEFAULT_VIEWER_URL,
        headless: bool = False,
        timeout_ms: int = 60_000,
        mesh_root: str | Path | None = None,
    ) -> None:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "playwright is required. Install with: "
                "pip install playwright && playwright install chromium"
            ) from exc

        self._urdf_path = Path(urdf_path).expanduser().resolve()
        if not self._urdf_path.is_file():
            raise FileNotFoundError(f"URDF not found: {self._urdf_path}")

        self._mesh_root = (
            Path(mesh_root).expanduser().resolve()
            if mesh_root is not None
            else self._urdf_path.parent
        )
        if not self._mesh_root.is_dir():
            raise NotADirectoryError(f"mesh_root is not a directory: {self._mesh_root}")

        self._url = url
        self._timeout_ms = timeout_ms
        self._joint_names: list[str] = []

        self._playwright = sync_playwright().start()
        self._browser = None
        self._page = None
        try:
            self._browser = self._playwright.chromium.launch(headless=headless)
            context = self._browser.new_context()
            self._page = context.new_page()
            self._page.goto(self._url, wait_until="domcontentloaded", timeout=self._timeout_ms)
            self._page.wait_for_function(
                "() => window.app && window.app.fileHandler",
                timeout=self._timeout_ms,
            )
            self._load_urdf()
            self._joint_names = self._fetch_joint_names()
        except Exception:
            self.close()
            raise

    def get_joint_names(self) -> list[str]:
        """Controllable (non-fixed) joint names, same order as ``step``."""
        return list(self._joint_names)

    def step(self, joint_values: Sequence[float]) -> None:
        """Fill viewer joint sliders in order with the given values (radians)."""
        self._ensure_open()
        values = [float(v) for v in joint_values]
        n_joints = len(self._joint_names)
        if len(values) > n_joints:
            warnings.warn(
                f"step got {len(values)} values but only {n_joints} controllable joints; "
                "extra values are ignored",
                stacklevel=2,
            )
            values = values[:n_joints]

        applied = self._page.evaluate(
            """({ names, values }) => {
                const n = Math.min(names.length, values.length);
                for (let i = 0; i < n; i++) {
                    const name = names[i];
                    const slider = document.querySelector(
                        '#joint-controls .joint-slider[data-joint="' +
                        CSS.escape(name) + '"]'
                    );
                    if (!slider) continue;
                    slider.value = String(values[i]);
                    slider.dispatchEvent(new Event('input', { bubbles: true }));
                }
                return n;
            }""",
            {"names": self._joint_names, "values": values},
        )
        if applied != len(values):
            warnings.warn(
                f"only applied {applied}/{len(values)} joint values "
                "(some sliders were missing)",
                stacklevel=2,
            )

    def close(self) -> None:
        """Close the browser and release Playwright."""
        if self._browser is not None:
            try:
                self._browser.close()
            except Exception:
                pass
            self._browser = None
        self._page = None
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                pass
            self._playwright = None

    def __enter__(self) -> "RobotSimulator":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._page is None or self._browser is None:
            raise RuntimeError("RobotSimulator is closed")

    def _load_urdf(self) -> None:
        assert self._page is not None
        assets = _collect_asset_files(self._mesh_root)
        urdf_rel = self._urdf_path.relative_to(self._mesh_root).as_posix()

        # Ensure the URDF itself is always present even if suffix filter missed it.
        if not any(rel == urdf_rel for rel, _ in assets):
            assets.append((urdf_rel, self._urdf_path))

        self._page.evaluate(
            """() => {
                const fh = window.app.fileHandler;
                fh.fileMap.clear();
                fh.availableModels = [];
            }"""
        )

        for rel_path, abs_path in assets:
            payload = {
                "relPath": rel_path,
                "name": abs_path.name,
                "mime": _guess_mime(abs_path),
                "b64": base64.b64encode(abs_path.read_bytes()).decode("ascii"),
            }
            self._page.evaluate(
                """({ relPath, name, mime, b64 }) => {
                    const binary = atob(b64);
                    const bytes = new Uint8Array(binary.length);
                    for (let i = 0; i < binary.length; i++) {
                        bytes[i] = binary.charCodeAt(i);
                    }
                    const file = new File([bytes], name, { type: mime });
                    const fh = window.app.fileHandler;
                    fh.fileMap.set(relPath, file);
                    fh.fileMap.set(name, file);
                    // Also key by leading "./" and basename-only variants used by loaders.
                    if (!relPath.startsWith('./')) {
                        fh.fileMap.set('./' + relPath, file);
                    }
                }""",
                payload,
            )

        self._page.evaluate(
            """async (urdfRel) => {
                const fh = window.app.fileHandler;
                const file = fh.fileMap.get(urdfRel);
                if (!file) {
                    throw new Error('URDF File object missing in fileMap: ' + urdfRel);
                }
                const info = {
                    file,
                    name: file.name,
                    type: 'urdf',
                    path: urdfRel,
                    category: 'model',
                    ext: file.name.split('.').pop().toLowerCase(),
                };
                fh.availableModels = [info];
                if (typeof fh.onFilesLoaded === 'function') {
                    fh.onFilesLoaded([info]);
                }
                await fh.loadFile(file);
            }""",
            urdf_rel,
        )

        self._page.wait_for_function(
            """() => {
                const app = window.app;
                return !!(app && app.currentModel && app.currentModel.joints
                          && app.currentModel.joints.size > 0);
            }""",
            timeout=self._timeout_ms,
        )
        # Joint UI is built asynchronously after model load.
        self._page.wait_for_selector(
            "#joint-controls .joint-slider, #joint-controls .empty-state",
            timeout=self._timeout_ms,
        )

    def _fetch_joint_names(self) -> list[str]:
        assert self._page is not None
        names = self._page.evaluate(
            """() => {
                const model = window.app && window.app.currentModel;
                if (!model || !model.joints) return [];
                const names = [];
                model.joints.forEach((joint, name) => {
                    if (joint.type !== 'fixed') names.push(name);
                });
                return names;
            }"""
        )
        return list(names)
