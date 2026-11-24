# BrightfieldNucleiSeg

**BrightfieldNucleiSeg** is a Jupyter-notebook pipeline that finds and counts the nuclei in the stained tissue of RGB brightfield images (e.g. histology sections), built on the Napari ecosystem. The nuclei colour is learnt from a few nuclei painted by hand, so the same workflow works for different stains without retraining a deep-learning model.

Current version: **v1.0** (`BrightfieldNucleiSeg_v1.0.ipynb`). The pipeline is also available as a [desktop app](#desktop-app-no-python-needed) that needs no Python installation.

### What's new in v1.0
- **Generic stain**: the tissue is the part of the image where one colour channel (`tissue_channel`) exceeds another (`reference_channel`) by `delta`. Blue over green (the defaults) suits a blue stain such as Alcian blue.
- **SVM classifier**: set `classifier = 'svm'` to score the pixels with a support vector machine instead of the colour density (KDE). Paint some background tissue next to the nuclei in the training window, and the SVM learns nuclei against background (two-class); without background it learns the boundary of the nuclei colours (one-class).
- **Nuclei counting**: the nuclei probability map is thresholded (Otsu or a fixed value), touching nuclei are split, and nuclei outside a size range are discarded. The count, the nuclei per mm² of tissue and one row per nucleus are exported to CSV.
- **Sizes in µm**: set the pixel size (`r_X`, `r_Y`) to get areas, diameters and positions in µm; left at 1.0 they are in pixels.
- **Faster nuclei scoring**: the colour model is fitted once and every distinct colour of the tissue is scored once, instead of refitting the model for every pixel. The KDE scores are the same.
- **Helper library** (`helpers/`): all processing lives in functions; the notebook calls one step per cell.

## Features
- **Tissue detection**: a moving window keeps the blocks where the stain colour exceeds the reference colour; small holes are filled and small islands removed. Only the tissue is searched for nuclei.
- **Training by painting**: with the paint brush in napari, paint over nuclei in green (and, optionally, over background tissue in red); the colours of the painted pixels are the training points. They are saved and reused on the next run.
- **Nuclei probability** (0–1), with one of two classifiers (`classifier`):
  - `'kde'` (default): how close each pixel's colour is to the nuclei colours, with a Gaussian kernel density estimate (1 = best match in the image);
  - `'svm'`: a support vector machine on hue, saturation and value — two-class (nuclei vs background) when background was painted, one-class (boundary of the nuclei colours) otherwise.
- **Nuclei counting**: threshold, split of touching nuclei (distance-transform watershed), size filter, per-nucleus measurements (area, equivalent diameter, centroid, eccentricity, mean probability).
- **Napari integration**: the tissue, the probability map and the counted nuclei are shown over the original image for checking.
- **Exports**: a multi-page TIFF (original, tissue, nuclei probability, nuclei labels), a per-nucleus CSV and a summary CSV.

## Repository Structure
```
.
├── BrightfieldNucleiSeg_v1.0.ipynb  # The notebook (current)
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
├── helpers/
│   ├── __init__.py
│   ├── notebook_helpers.py          # Tissue detection, training, nuclei scoring, counting and export
│   └── notebook_setup_helpers.py    # Import loader
├── app/
│   ├── gui.py                       # Desktop app: napari window with a settings panel
│   └── __main__.py                  # `python -m app`
├── packaging/
│   ├── BrightfieldNucleiSeg.spec    # PyInstaller build of the desktop app
│   └── launcher.py
└── .github/workflows/build-app.yml  # Builds the app and attaches it to each GitHub release
```

## Desktop App (no Python needed)

The same pipeline is available as a desktop app, for users who don't want to install Python or use Jupyter. It uses the same code as the notebook (`helpers/notebook_helpers.py`).

### Download and start

Download the file for your system from the [**Releases**](https://github.com/edoborgiani/BrightfieldNucleiSeg/releases) page (under *Assets*), unzip it and start the app:

| System | File | Start |
|---|---|---|
| Windows | `BrightfieldNucleiSeg-<version>-Windows.zip` | Unzip, open the `BrightfieldNucleiSeg` folder and double-click `BrightfieldNucleiSeg.exe`. If Windows shows *"Windows protected your PC"*, click **More info → Run anyway** (the app is not code-signed). |
| macOS (Apple Silicon) | `BrightfieldNucleiSeg-<version>-macOS-AppleSilicon.zip` | Unzip and move `BrightfieldNucleiSeg.app` to Applications. The first time, **right-click → Open → Open** (the app is not notarized). If macOS says the app *"is damaged"*, run `xattr -cr /Applications/BrightfieldNucleiSeg.app` in Terminal once. |
| Linux | `BrightfieldNucleiSeg-<version>-Linux.tar.gz` | `tar -xzf BrightfieldNucleiSeg-*-Linux.tar.gz`, then run `./BrightfieldNucleiSeg/BrightfieldNucleiSeg`. |

The first start takes a little longer (up to a minute) while the app unpacks.

### Use

napari opens with the **BrightfieldNucleiSeg** panel on the right. Hover over a setting to see what it does; the settings are the same as in the notebook (Cell 3).

1. **Files**: choose the **input image**. Optionally choose a different **training image** (the image the nuclei are painted on) and an **output folder** (by default, the folder of the input image).
2. Set the **pixel size** and the other settings, then press **1. Find tissue**. The tissue is shown in green; change the tissue settings and press 1 again until it fits.
3. Press **2. Train**. If **Reuse saved training points** is ticked and the output folder already has training points for the training image, they are loaded. Otherwise, the paint brush is selected: paint over as many nuclei as possible in the **Nuclei (training)** layer (green). Optionally, select **Background (training, optional)** and paint over tissue that is not nuclei (red); the SVM classifier then learns nuclei against background. The brush size and the eraser are in the layer controls (top left). Pressing 3 again after more painting or erasing retrains with the updated paint.
4. Press **3. Detect, count and save**. The nuclei probability (green) and the counted nuclei (coloured labels) are shown over the image, the count and density appear in the panel, and the results are saved. To recount, change the settings (e.g. threshold, classifier, nucleus size) and press 3 again; the files are overwritten.

The log at the bottom of the panel shows every step and where each file was saved.

### Outputs (in the output folder)

| File | Contents |
|---|---|
| `<image>_output.tiff` | P1 original image, P2 tissue, P3 nuclei probability, P4 nuclei labels |
| `<image>_nuclei.csv` | One row per nucleus (area, diameter, position, eccentricity, mean probability) |
| `<image>_nuclei_summary.csv` | Count, threshold, tissue area, nuclei per mm², mean nucleus area |
| `<image>_settings.json` | All settings used, to reproduce the result |
| `<training image>_training_points.csv`, `_background_points.csv` | The training points, reused on the next run |

### Run the app from source

In the environment from [Getting Started](#getting-started), from the repository folder:

```bash
python -m app
```

### Publishing a new version (maintainers)

Push a version tag (`git tag v1.1.0`, then `git push origin v1.1.0`), or create a release on GitHub (*Releases → Draft a new release*, with a new tag). The **Build app** workflow (`.github/workflows/build-app.yml`) then builds the app on Windows, macOS and Linux, checks that each build starts, and publishes the three archives on the release of that tag, creating the release if needed (about 20–30 minutes). To test a build without a release, run the workflow by hand from the *Actions* tab; the archives are then kept as workflow artifacts. To build locally: `pip install pyinstaller`, then `pyinstaller packaging/BrightfieldNucleiSeg.spec --noconfirm` (output in `dist/`).

## Getting Started

Type (or paste) **one command at a time**, press **Enter**, and wait for it to finish before the next one.

### Prerequisites

- **Python 3.10–3.13** (3.10 is the most tested). Download from [python.org/downloads](https://www.python.org/downloads/).
- **Git**, to download the repository. Download from [git-scm.com/downloads](https://git-scm.com/downloads).
- **[`uv`](https://github.com/astral-sh/uv)** is installed in the steps below. It is used instead of plain `pip` because it is much faster; `pip install -r requirements.txt` works too.

### Windows

> **Use PowerShell, not Command Prompt.** Open the Start menu and search for "PowerShell" (dark blue icon with `>_`). The VS Code terminal and Windows Terminal also use PowerShell by default.

1. **Check that Python is installed** — it should print `Python 3.1x.x`:
   ```powershell
   python --version
   ```
   If `python` is not recognized, use the Python Launcher instead: replace `python` with `py -3.10` (or your version) in step 5.

2. **Go to the folder where you want the project** (e.g. Documents):
   ```powershell
   cd $HOME\Documents
   ```

3. **Download the repository:**
   ```powershell
   git clone https://github.com/edoborgiani/BrightfieldNucleiSeg.git
   ```

4. **Enter the project folder:**
   ```powershell
   cd BrightfieldNucleiSeg
   ```

5. **Create a virtual environment** (an isolated Python for this project):
   ```powershell
   python -m venv .venv
   ```

6. **Activate it** — `(.venv)` appears at the start of the prompt:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```
   If you get an error about *running scripts being disabled*, run the command below once, answer `Y`, then repeat step 6:
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```

7. **Install `uv`:**
   ```powershell
   pip install uv
   ```

8. **Install the dependencies** (takes a few minutes):
   ```powershell
   uv pip install -r requirements.txt
   ```

9. **Launch Jupyter** — it opens in your browser:
   ```powershell
   jupyter notebook
   ```

10. **Open the notebook** `BrightfieldNucleiSeg_v1.0.ipynb`.

**Next time**, open PowerShell in the project folder and repeat only step 6 (activate) and step 9 (launch Jupyter).

---

### macOS

Open the **Terminal** app (Applications → Utilities → Terminal).

1. **Check that Python is installed** — it should print `Python 3.1x.x`:
   ```bash
   python3 --version
   ```

2. **Go to the folder where you want the project** (e.g. Documents):
   ```bash
   cd ~/Documents
   ```

3. **Download the repository:**
   ```bash
   git clone https://github.com/edoborgiani/BrightfieldNucleiSeg.git
   ```

4. **Enter the project folder:**
   ```bash
   cd BrightfieldNucleiSeg
   ```

5. **Create a virtual environment** (an isolated Python for this project):
   ```bash
   python3 -m venv .venv
   ```

6. **Activate it** — `(.venv)` appears at the start of the prompt:
   ```bash
   source .venv/bin/activate
   ```

7. **Install `uv`:**
   ```bash
   pip install uv
   ```

8. **Install the dependencies** (takes a few minutes):
   ```bash
   uv pip install -r requirements.txt
   ```

9. **Launch Jupyter** — it opens in your browser:
   ```bash
   jupyter notebook
   ```

10. **Open the notebook** `BrightfieldNucleiSeg_v1.0.ipynb`.

**Next time**, open Terminal in the project folder and repeat only step 6 (activate) and step 9 (launch Jupyter).

---

### Linux

Open a terminal.

1. **Check that Python is installed** — it should print `Python 3.1x.x`:
   ```bash
   python3 --version
   ```

2. **Go to the folder where you want the project** (e.g. your home folder):
   ```bash
   cd ~
   ```

3. **Download the repository:**
   ```bash
   git clone https://github.com/edoborgiani/BrightfieldNucleiSeg.git
   ```

4. **Enter the project folder:**
   ```bash
   cd BrightfieldNucleiSeg
   ```

5. **Create a virtual environment** (an isolated Python for this project):
   ```bash
   python3 -m venv .venv
   ```
   On Debian/Ubuntu, if this fails with `ensurepip is not available`, run the command below (use e.g. `python3.10-venv` for a non-default version), then repeat step 5:
   ```bash
   sudo apt-get install python3-venv
   ```

6. **Activate it** — `(.venv)` appears at the start of the prompt:
   ```bash
   source .venv/bin/activate
   ```

7. **Install `uv`:**
   ```bash
   pip install uv
   ```

8. **Install the dependencies** (takes a few minutes):
   ```bash
   uv pip install -r requirements.txt
   ```

9. **Launch Jupyter** — it opens in your browser:
   ```bash
   jupyter notebook
   ```

10. **Open the notebook** `BrightfieldNucleiSeg_v1.0.ipynb`.

**Next time**, open a terminal in the project folder and repeat only step 6 (activate) and step 9 (launch Jupyter).

#### Headless servers only

On a server without a display (e.g. an HPC cluster over SSH), napari needs a virtual display. Not needed on a desktop Linux installation. Before step 9:

- **Install the virtual display:**

  ```bash
  sudo apt-get install libxcb-xinerama0 xvfb
  ```

- **Point napari to it:**

  ```bash
  export DISPLAY=:99
  ```

- **Start it in the background:**

  ```bash
  Xvfb :99 -screen 0 1024x768x24 &
  ```

Painting the training nuclei (Cell 7) needs a real display; on a headless server, paint them once on a desktop and copy the saved `<training image>_training_points.csv` next to the notebook.

## Usage

- Run the notebook cells in order. Each code cell has a one-line description right above it (**Cell N** — title), each setting is explained by a short comment on its line, and the notebook is divided into six sections: imports → inputs and setup → tissue → training → nuclei detection and counting → export.
- The first cell calls `load_notebook_setup()` to import all required libraries in one step; the second calls `reload_helpers()` so edits to the helper file take effect without restarting the kernel.
- Cell 3 is the only cell to edit for a new dataset. Replace the `path/to/...` placeholders with your image.
- All processing logic lives in `helpers/notebook_helpers.py` — customize functions there rather than in the notebook.
- **Tuning the count:** check the counted nuclei in napari (Cell 11). Too many / too few nuclei → change `nuclei_threshold` (a number in 0–1 instead of `'otsu'`; with the SVM, 0.5 is its own decision boundary) or the classifier settings (`bandwidth`, `svm_C`, `svm_nu`; then re-run from Cell 9). Background tissue counted as nuclei → paint over it in the background layer in Cell 7 (`use_saved_training = False`) and use `classifier = 'svm'`. Single nuclei cut in two → raise `nuclei_diameter` or set `split_touching = False`. Debris counted as nuclei → raise `min_nucleus_area`.
- Outputs are written to the folder the notebook runs in.

## Detailed Workflow

### 1. Import Libraries and Helpers (Cells 1-2)
Cell 1 loads all required imports via `load_notebook_setup()`. Cell 2 calls `reload_helpers()` to reload `helpers/notebook_helpers.py` without restarting the kernel.

### 2. Inputs and Setup (Cells 3-4)
- **Cell 3 — Settings.** The only cell to edit for a new dataset:
  - `input_file`: the RGB image to analyse (`.tif`, `.png`, `.jpg`, anything Pillow reads; an alpha channel is dropped).
  - `training_file`: the RGB image the nuclei are painted on (by default the same image); `use_saved_training`: reuse the saved training points.
  - `r_X`, `r_Y`: pixel size in µm.
  - Tissue: `tissue_channel`, `reference_channel` (0 = red, 1 = green, 2 = blue), `delta`, `step`, `holes_threshold`, `island_threshold`.
  - Nuclei detection: `classifier` (`'kde'` or `'svm'`), `bandwidth` (KDE), `svm_C` (two-class SVM), `svm_nu` (one-class SVM), `max_training_points` (SVM).
  - Nuclei counting: `nuclei_threshold`, `nuclei_diameter`, `min_nucleus_area`, `max_nucleus_area`, `split_touching`.
- **Cell 4 — Load the image** with `load_rgb_image()`.

### 3. Tissue (Cells 5-6)
- `find_tissue_roi()` moves a `2 × step` px window over the image in steps of `step` px and keeps the blocks whose mean `tissue_channel` exceeds their mean `reference_channel` by at least `delta`. Holes smaller than `holes_threshold` px are filled and islands smaller than `island_threshold` px removed. It returns the tissue mask and the image with everything outside the tissue set to 0.
- `view_roi()` shows the tissue mask over the image in napari.

### 4. Training (Cells 7-8)
- `collect_training_points()` reuses `<training image>_training_points.csv` (and `<training image>_background_points.csv`, if it exists) when `use_saved_training = True`; training points saved by earlier versions of the pipeline (`<training image>_yes_points.csv`) are also found. Otherwise napari opens on the training image with two paint layers and the paint brush selected: paint over as many nuclei as possible in **Nuclei** (green) and, optionally, over tissue that is not nuclei in **Background (optional)** (red), then close the window. The brush size and the eraser are in the layer controls (top left). The RGB values of the painted pixels are the training points (a pixel painted in both layers counts as nucleus); they are saved to the two CSV files.
- `plot_training_points()` shows their colour distribution in the RG, RB and GB planes (background as grey crosses).

### 5. Nuclei Detection and Counting (Cells 9-11)
- `compute_nuclei_probability()` fits the colour model chosen with `classifier` and scores every distinct colour of the tissue once (0–1). Pixels outside the tissue are 0.
  - `'kde'`: a Gaussian kernel density estimate (`bandwidth`, in RGB units) of the nuclei points; the density of each colour is divided by the highest one in the image. The background points are not used.
  - `'svm'` with background points: a two-class SVM (RBF kernel, `svm_C`, balanced class weights) trained on nuclei vs background; the value is the probability of being a nucleus (Platt scaling).
  - `'svm'` without background points: a one-class SVM (RBF kernel, `svm_nu`) around the nuclei colours; the value is a sigmoid of the distance to its boundary, so 0.5 is on the boundary.
  - SVM features: hue, saturation and value as a cone (S·cos H, S·sin H, V), standardized, so that red hues at both ends of the hue circle stay close and the hue of near-grey pixels counts little. At most `max_training_points` random points per class are used (fixed seed, so the result is reproducible).
- `count_nuclei()`:
  - thresholds the probability map within the tissue: `nuclei_threshold = 'otsu'` computes the threshold from the tissue pixels, a number in 0–1 is used as given;
  - fills holes inside nuclei smaller than `min_nucleus_area`;
  - with `split_touching = True`, separates touching nuclei with a watershed on the distance transform, seeded at least half a `nuclei_diameter` apart;
  - discards objects smaller than `min_nucleus_area` or larger than `max_nucleus_area` µm²;
  - measures every nucleus (`nuclei_df`: area, equivalent diameter, centroid, eccentricity, mean probability) and prints the count and the nuclei per mm² of tissue (`nuclei_summary`).
- `view_nuclei()` shows the probability map and the counted nuclei (labels) over the original image in napari.

### 6. Export (Cells 12-13)
- `export_output_tiff()`: `<image>_output.tiff`, pages: P1 original image, P2 tissue, P3 nuclei probability (32-bit float), P4 nuclei labels (32-bit integer).
- `export_nuclei_table()`: `<image>_nuclei.csv` (one row per nucleus) and `<image>_nuclei_summary.csv` (count, threshold, tissue area in mm², nuclei per mm², mean nucleus area).

## Validation

The nuclei counts have not yet been validated against manual counts. Until then, check the counted nuclei in napari (Cell 11) for every new stain or imaging setup.

## Requirements
See `requirements.txt` for the full list. Key dependencies:
- `napari[all]` with `PyQt6`, `numpy`, `scipy`, `scikit-image>=0.19`, `scikit-learn`, `matplotlib`, `pandas`, `Pillow`, `tqdm`
- `jupyter`, with `ipykernel<7`: with ipykernel 7 napari windows don't open (Windows) or freeze (macOS). On an existing environment, run `uv pip install "ipykernel<7"` and restart the kernel.

## Contributing
Contributions are welcome. Please open issues or pull requests for bug fixes, improvements, or new features.

## License
A license has not been chosen yet. Until one is added, please contact the author before reusing the code.

## Acknowledgments
- Napari team and contributors
- scikit-image, scikit-learn, numpy, scipy, and matplotlib communities

---
For questions or support, please open an [issue on GitHub](https://github.com/edoborgiani/BrightfieldNucleiSeg/issues).
