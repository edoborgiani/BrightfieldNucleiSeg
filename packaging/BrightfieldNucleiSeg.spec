# PyInstaller spec of the BrightfieldNucleiSeg desktop app.
#
# Build from the repository root (in an environment with requirements.txt and
# pyinstaller installed):
#
#     pyinstaller packaging/BrightfieldNucleiSeg.spec --noconfirm
#
# Output: dist/BrightfieldNucleiSeg/ (Windows, Linux) or dist/BrightfieldNucleiSeg.app (macOS).

import os
import sys

from PyInstaller.utils.hooks import collect_all, copy_metadata

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
NAME = "BrightfieldNucleiSeg"

datas, binaries, hiddenimports = [], [], []

# napari and its ecosystem load icons, shaders, plugin manifests and
# submodules dynamically: bundle them whole.
for package in ("napari", "napari_builtins", "napari_resources", "napari_svg", "vispy",
                "magicgui", "superqt", "app_model", "npe2", "in_n_out", "psygnal",
                "pydantic_extra_types", "pint", "pyconify"):
    try:
        package_datas, package_binaries, package_hidden = collect_all(package)
    except Exception as error:  # an optional package that is not installed
        print(f"[spec] skipping {package}: {error}")
        continue
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hidden

# napari finds its builtin readers/writers through package entry points, which
# live in the distribution metadata.
datas += copy_metadata("napari", recursive=True)

hiddenimports += [
    "app.gui",
    "helpers.notebook_helpers",
    "sklearn.neighbors._partition_nodes",
    "sklearn.utils._typedefs",
    "sklearn.utils._heap",
    "sklearn.utils._sorting",
    "sklearn.utils._vector_sentinel",
]

# Not used by the app; the notebook stack and other Qt bindings would only add
# size (and two Qt bindings make PyInstaller fail).
excludes = [
    "PyQt5", "PySide2", "PySide6", "tkinter",
    "IPython.kernel", "ipykernel", "jupyter", "jupyterlab", "notebook", "jupyter_server",
    "nbconvert", "nbformat", "napari_console", "qtconsole",
    "pytest", "numba", "llvmlite",
]

a = Analysis(
    [os.path.join(SPECPATH, "launcher.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=NAME,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    upx=False,
)

coll = COLLECT(exe, a.binaries, a.datas, name=NAME, upx=False)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name=f"{NAME}.app",
        bundle_identifier="io.github.edoborgiani.brightfieldnucleiseg",
        info_plist={
            "NSHighResolutionCapable": True,
            "CFBundleShortVersionString": os.environ.get("APP_VERSION", "1.0").lstrip("v"),
        },
    )
