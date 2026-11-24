"""BrightfieldNucleiSeg desktop app: the notebook pipeline in one napari window.

A settings panel is docked on the right of napari. The user picks the image
and the settings, then runs three steps:

1. Find tissue          -> the tissue mask is shown over the image.
2. Train                -> reuse the saved training points, or draw ellipses
                           over nuclei (and optionally background) in napari.
3. Detect, count, save  -> the nuclei probability and the counted nuclei are
                           shown, and every output is saved to the output folder.

The processing is done by ``helpers/notebook_helpers.py``, the same code the
notebook uses.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from datetime import datetime

import napari
import numpy as np
from napari.qt.threading import create_worker
from PIL import Image
from qtpy.QtCore import QObject, Qt, Signal
from qtpy.QtGui import QTextCursor
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from helpers import notebook_helpers as nh

APP_NAME = "BrightfieldNucleiSeg"
APP_VERSION = "1.0"

IMAGE_FILTER = "Images (*.tif *.tiff *.png *.jpg *.jpeg *.bmp);;All files (*)"
CHANNELS = ["Red", "Green", "Blue"]

# Histology scans are often larger than Pillow's decompression-bomb limit.
Image.MAX_IMAGE_PIXELS = None


# --------------------------------------------------------------------------
# Log: everything the helpers print goes to the panel
# --------------------------------------------------------------------------

class LogStream(QObject):
    """File-like object that forwards text to a Qt signal (thread safe)."""

    text_written = Signal(str)

    def __init__(self, original=None):
        super().__init__()
        self._original = original

    def write(self, text):
        if text:
            self.text_written.emit(str(text))
            if self._original is not None:
                try:
                    self._original.write(text)
                except Exception:
                    pass
        return len(text) if text else 0

    def flush(self):
        if self._original is not None:
            try:
                self._original.flush()
            except Exception:
                pass

    def isatty(self):
        return False


# --------------------------------------------------------------------------
# Small widget factories
# --------------------------------------------------------------------------

def _double(value, minimum, maximum, decimals=2, step=1.0, suffix="", tooltip=""):
    box = QDoubleSpinBox()
    box.setRange(minimum, maximum)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    if suffix:
        box.setSuffix(f" {suffix}")
    box.setToolTip(tooltip)
    return box


def _int(value, minimum, maximum, step=1, suffix="", tooltip=""):
    box = QSpinBox()
    box.setRange(minimum, maximum)
    box.setSingleStep(step)
    box.setValue(value)
    if suffix:
        box.setSuffix(f" {suffix}")
    box.setToolTip(tooltip)
    return box


def _channel(index, tooltip):
    box = QComboBox()
    box.addItems(CHANNELS)
    box.setCurrentIndex(index)
    box.setToolTip(tooltip)
    return box


class PathField(QWidget):
    """A line edit with a browse button, for a file or a folder."""

    def __init__(self, placeholder, kind="file", tooltip=""):
        super().__init__()
        self.kind = kind
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.edit.setToolTip(tooltip)
        button = QToolButton()
        button.setText("…")
        button.setToolTip("Browse")
        button.clicked.connect(self._browse)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.edit)
        layout.addWidget(button)

    def _browse(self):
        start = self.text() or os.path.expanduser("~")
        if self.kind == "folder":
            path = QFileDialog.getExistingDirectory(self, "Choose the output folder", start)
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Choose an image", start, IMAGE_FILTER)
        if path:
            self.edit.setText(os.path.normpath(path))

    def text(self):
        return self.edit.text().strip().strip('"')


# --------------------------------------------------------------------------
# The panel
# --------------------------------------------------------------------------

class SegmentationPanel(QWidget):
    """Settings, the three steps and a log, docked in the napari window."""

    def __init__(self, viewer: napari.Viewer):
        super().__init__()
        self.viewer = viewer
        self._worker = None
        self._reset_state()
        self._build_ui()

    # ---- state ---------------------------------------------------------

    def _reset_state(self):
        self.image = None
        self.image_key = None          # (input path, tissue settings) the tissue was found with
        self.tissue_image = None
        self.tissue_mask = None
        self.training_image = None
        self.training_key = None       # (training path, output folder) of the training points
        self.nuclei_points = None
        self.background_points = None
        self.nuclei_shapes = None      # shapes layers while drawing
        self.background_shapes = None

    # ---- UI ------------------------------------------------------------

    def _build_ui(self):
        content = QWidget()
        layout = QVBoxLayout(content)

        # Files
        files = QGroupBox("Files")
        form = QFormLayout(files)
        self.input_path = PathField("RGB image to analyse",
                                    tooltip="The RGB brightfield image (.tif, .png, .jpg, ...).")
        self.training_path = PathField("same as the input image",
                                       tooltip="The RGB image the nuclei are drawn on. "
                                               "Leave empty to draw on the input image.")
        self.output_path = PathField("same folder as the input image", kind="folder",
                                     tooltip="Where the results and the training points are saved.")
        self.use_saved = QCheckBox("Reuse saved training points")
        self.use_saved.setChecked(True)
        self.use_saved.setToolTip("Reuse <training image>_training_points.csv from the output folder "
                                  "if it exists. Untick to draw the nuclei again (overwrites them).")
        form.addRow("Input image", self.input_path)
        form.addRow("Training image", self.training_path)
        form.addRow("Output folder", self.output_path)
        form.addRow(self.use_saved)
        layout.addWidget(files)

        # Pixel size
        pixel = QGroupBox("Pixel size (1.0 = sizes in pixels)")
        form = QFormLayout(pixel)
        self.r_x = _double(1.0, 0.0001, 10000, decimals=4, step=0.1, suffix="µm/px")
        self.r_y = _double(1.0, 0.0001, 10000, decimals=4, step=0.1, suffix="µm/px")
        form.addRow("X", self.r_x)
        form.addRow("Y", self.r_y)
        layout.addWidget(pixel)

        # Tissue
        tissue = QGroupBox("Tissue")
        form = QFormLayout(tissue)
        self.tissue_channel = _channel(2, "Colour of the tissue stain.")
        self.reference_channel = _channel(1, "Colour the stain is compared with.")
        self.delta = _int(30, 0, 255, tooltip="Tissue = the stain colour exceeds the reference by at "
                                              "least this (0-255). Smaller = more false positives, "
                                              "larger = more false negatives.")
        self.step = _int(5, 1, 500, suffix="px", tooltip="Size of the search window. Smaller = finer "
                                                         "tissue outline but slower.")
        self.holes_threshold = _int(100000, 0, 2_000_000_000, step=1000, suffix="px",
                                    tooltip="Holes in the tissue smaller than this are filled.")
        self.island_threshold = _int(1000, 0, 2_000_000_000, step=100, suffix="px",
                                     tooltip="Tissue islands smaller than this are removed.")
        form.addRow("Stain colour", self.tissue_channel)
        form.addRow("Reference colour", self.reference_channel)
        form.addRow("Delta", self.delta)
        form.addRow("Window step", self.step)
        form.addRow("Fill holes below", self.holes_threshold)
        form.addRow("Remove islands below", self.island_threshold)
        layout.addWidget(tissue)

        # Nuclei detection
        detection = QGroupBox("Nuclei detection")
        form = QFormLayout(detection)
        self.classifier = QComboBox()
        self.classifier.addItem("KDE (colour density)", "kde")
        self.classifier.addItem("SVM (support vector machine)", "svm")
        self.classifier.setToolTip("SVM: two-class if background was drawn, one-class otherwise.")
        self.bandwidth = _double(20.0, 0.1, 255, decimals=1, tooltip="KDE bandwidth in RGB units "
                                 "(0-255). Larger = more permissive colour match.")
        self.svm_c = _double(1.0, 0.001, 10000, decimals=3, step=0.5, tooltip="Two-class SVM: larger "
                             "= tighter fit to the training points (risk of overfitting).")
        self.svm_nu = _double(0.1, 0.001, 1.0, decimals=3, step=0.05, tooltip="One-class SVM: fraction "
                              "of the training nuclei pixels allowed outside the boundary.")
        self.max_points = _int(5000, 100, 1_000_000, step=1000, tooltip="SVM: at most this many random "
                               "points per class (training time grows ~ points²).")
        form.addRow("Classifier", self.classifier)
        form.addRow("KDE bandwidth", self.bandwidth)
        form.addRow("SVM C", self.svm_c)
        form.addRow("SVM nu", self.svm_nu)
        form.addRow("SVM max points", self.max_points)
        self.classifier.currentIndexChanged.connect(self._update_enabled)
        layout.addWidget(detection)

        # Counting
        counting = QGroupBox("Nuclei counting")
        form = QFormLayout(counting)
        self.threshold_mode = QComboBox()
        self.threshold_mode.addItem("Otsu (automatic)", "otsu")
        self.threshold_mode.addItem("Fixed value", "fixed")
        self.threshold_value = _double(0.5, 0.0, 1.0, decimals=3, step=0.05,
                                       tooltip="Applied to the nuclei probability (0-1). With the "
                                               "SVM, 0.5 is its own decision boundary.")
        self.nuclei_diameter = _double(8.0, 0.01, 10000, decimals=2, suffix="µm",
                                       tooltip="Typical nucleus diameter (used to split touching nuclei).")
        self.min_area = _double(10.0, 0.0, 1e9, decimals=2, suffix="µm²",
                                tooltip="Smaller objects are discarded.")
        self.max_area = _double(0.0, 0.0, 1e9, decimals=2, suffix="µm²",
                                tooltip="Larger objects are discarded (0 = no limit).")
        self.max_area.setSpecialValueText("No limit")
        self.split_touching = QCheckBox("Split touching nuclei (watershed)")
        self.split_touching.setChecked(True)
        form.addRow("Threshold", self.threshold_mode)
        form.addRow("Fixed threshold", self.threshold_value)
        form.addRow("Nucleus diameter", self.nuclei_diameter)
        form.addRow("Min nucleus area", self.min_area)
        form.addRow("Max nucleus area", self.max_area)
        form.addRow(self.split_touching)
        self.threshold_mode.currentIndexChanged.connect(self._update_enabled)
        layout.addWidget(counting)

        # Steps
        steps = QGroupBox("Run")
        steps_layout = QVBoxLayout(steps)
        self.tissue_button = QPushButton("1. Find tissue")
        self.train_button = QPushButton("2. Train (draw nuclei)")
        self.detect_button = QPushButton("3. Detect, count and save")
        self.tissue_button.clicked.connect(self.run_tissue)
        self.train_button.clicked.connect(self.run_training)
        self.detect_button.clicked.connect(self.run_detection)
        for button in (self.tissue_button, self.train_button, self.detect_button):
            button.setMinimumHeight(30)
            steps_layout.addWidget(button)
        self.status = QLabel("Choose an input image, then press 1.")
        self.status.setWordWrap(True)
        steps_layout.addWidget(self.status)
        layout.addWidget(steps)

        # Log
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(140)
        self.log.setPlaceholderText("Messages appear here.")
        layout.addWidget(QLabel("Log"))
        layout.addWidget(self.log)
        layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        self.setMinimumWidth(380)
        self._update_enabled()

    def _update_enabled(self):
        svm = self.classifier.currentData() == "svm"
        self.bandwidth.setEnabled(not svm)
        self.svm_c.setEnabled(svm)
        self.svm_nu.setEnabled(svm)
        self.max_points.setEnabled(svm)
        self.threshold_value.setEnabled(self.threshold_mode.currentData() == "fixed")

    def append_log(self, text):
        self.log.moveCursor(QTextCursor.End)
        self.log.insertPlainText(text)
        self.log.ensureCursorVisible()

    def _set_busy(self, busy, message=""):
        for button in (self.tissue_button, self.train_button, self.detect_button):
            button.setEnabled(not busy)
        if message:
            self.status.setText(message)

    # ---- settings ------------------------------------------------------

    def settings(self):
        """The current settings, with the same names as in the notebook."""
        input_file = self.input_path.text()
        training_file = self.training_path.text() or input_file
        output_dir = self.output_path.text() or (os.path.dirname(os.path.abspath(input_file))
                                                 if input_file else "")
        threshold = ("otsu" if self.threshold_mode.currentData() == "otsu"
                     else float(self.threshold_value.value()))
        return {
            "input_file": input_file,
            "training_file": training_file,
            "output_folder": output_dir,
            "use_saved_training": self.use_saved.isChecked(),
            "r_X": self.r_x.value(),
            "r_Y": self.r_y.value(),
            "tissue_channel": self.tissue_channel.currentIndex(),
            "reference_channel": self.reference_channel.currentIndex(),
            "delta": self.delta.value(),
            "step": self.step.value(),
            "holes_threshold": self.holes_threshold.value(),
            "island_threshold": self.island_threshold.value(),
            "classifier": self.classifier.currentData(),
            "bandwidth": self.bandwidth.value(),
            "svm_C": self.svm_c.value(),
            "svm_nu": self.svm_nu.value(),
            "max_training_points": self.max_points.value(),
            "nuclei_threshold": threshold,
            "nuclei_diameter": self.nuclei_diameter.value(),
            "min_nucleus_area": self.min_area.value(),
            "max_nucleus_area": self.max_area.value() or None,
            "split_touching": self.split_touching.isChecked(),
        }

    @staticmethod
    def _tissue_key(s):
        return (os.path.abspath(s["input_file"]), s["tissue_channel"], s["reference_channel"],
                s["delta"], s["step"], s["holes_threshold"], s["island_threshold"])

    @staticmethod
    def _stem(path, output_dir):
        return os.path.join(output_dir, os.path.splitext(os.path.basename(path))[0])

    def _check_inputs(self, s, need_training=False):
        if not s["input_file"]:
            raise UserError("Choose an input image first.")
        if not os.path.isfile(s["input_file"]):
            raise UserError(f"The input image does not exist:\n{s['input_file']}")
        if need_training and not os.path.isfile(s["training_file"]):
            raise UserError(f"The training image does not exist:\n{s['training_file']}")
        if s["tissue_channel"] == s["reference_channel"]:
            raise UserError("The stain colour and the reference colour must be different.")
        os.makedirs(s["output_folder"], exist_ok=True)

    # ---- background work ----------------------------------------------

    def _start(self, function, on_done, message):
        self._set_busy(True, message)
        worker = create_worker(function, _start_thread=False)
        worker.returned.connect(on_done)
        worker.errored.connect(self._on_error)
        worker.finished.connect(lambda: self._set_busy(False))
        self._worker = worker
        worker.start()

    def _on_error(self, error):
        if isinstance(error, UserError):
            message = str(error)
        else:
            message = f"{type(error).__name__}: {error}"
            print("".join(traceback.format_exception(type(error), error, error.__traceback__)))
        self.status.setText("Error - see the log.")
        QMessageBox.critical(self, APP_NAME, message)

    def _guard(self, function):
        """Run a UI-thread step, reporting errors in a message box."""
        try:
            function()
        except Exception as error:  # noqa: BLE001 - shown to the user
            self._on_error(error)

    # ---- layers --------------------------------------------------------

    def _replace_layer(self, name):
        if name in self.viewer.layers:
            self.viewer.layers.remove(name)

    def _show_tissue(self):
        for name in ("Original", "Tissue"):
            self._replace_layer(name)
        self.viewer.add_image(self.image, name="Original", colormap="grey", blending="additive")
        self.viewer.add_image(self.tissue_mask, name="Tissue", colormap="green",
                              blending="additive", opacity=0.5)
        # Keep the drawn shapes, and later results, on top.
        for layer in list(self.viewer.layers):
            if layer.name not in ("Original", "Tissue"):
                self.viewer.layers.move(self.viewer.layers.index(layer), len(self.viewer.layers))
        self.viewer.layers.move(self.viewer.layers.index("Original"), 0)
        self.viewer.layers.move(self.viewer.layers.index("Tissue"), 1)
        self.viewer.reset_view()

    # ---- step 1: tissue ------------------------------------------------

    def _find_tissue(self, s):
        """Load the image and find the tissue (worker thread)."""
        image, _ = nh.load_rgb_image(s["input_file"])
        tissue_image, tissue_mask = nh.find_tissue_roi(
            image,
            tissue_channel=s["tissue_channel"],
            reference_channel=s["reference_channel"],
            step=s["step"],
            delta=s["delta"],
            holes_threshold=s["holes_threshold"],
            island_threshold=s["island_threshold"],
        )
        return image, tissue_image, tissue_mask

    def _store_tissue(self, s, result):
        self.image, self.tissue_image, self.tissue_mask = result
        self.image_key = self._tissue_key(s)

    def run_tissue(self):
        def start():
            s = self.settings()
            self._check_inputs(s)
            print(f"\n=== 1. Find tissue: {os.path.basename(s['input_file'])} ===")

            def done(result):
                self._store_tissue(s, result)
                self._show_tissue()
                self.status.setText("Tissue found (green). Adjust the tissue settings and press 1 "
                                    "again if needed, otherwise press 2.")

            self._start(lambda: self._find_tissue(s), done, "Finding the tissue…")

        self._guard(start)

    # ---- step 2: training ---------------------------------------------

    def _drawing(self):
        return (self.nuclei_shapes is not None and self.nuclei_shapes in self.viewer.layers)

    def run_training(self):
        self._guard(self._run_training)

    def _run_training(self, force_draw=False):
        s = self.settings()
        self._check_inputs(s, need_training=True)
        training_stem = self._stem(s["training_file"], s["output_folder"])
        print(f"\n=== 2. Training: {os.path.basename(s['training_file'])} ===")

        if s["use_saved_training"] and not force_draw:
            saved = nh.load_training_points(training_stem)
            if saved is not None:
                self._remove_training_layers()
                self.nuclei_points, self.background_points = saved
                self.training_key = (os.path.abspath(s["training_file"]), s["output_folder"])
                self.status.setText("Saved training points loaded. Press 3. To draw the nuclei "
                                    "again, untick 'Reuse saved training points' and press 2.")
                return True
            print(f"No saved training points in {s['output_folder']}: draw them.")

        if self._drawing():
            for layer in (self.nuclei_shapes, self.background_shapes):
                layer.visible = True
            self.viewer.layers.selection.active = self.nuclei_shapes
            self.nuclei_shapes.mode = "add_ellipse"
            self.status.setText("Draw (or edit) ellipses in 'Nuclei (training)', then press 3.")
            return False

        same_image = os.path.abspath(s["training_file"]) == os.path.abspath(s["input_file"])
        if same_image and self.image is not None and self.image_key and \
                self.image_key[0] == os.path.abspath(s["input_file"]):
            self.training_image = self.image
        else:
            self.training_image, _ = nh.load_rgb_image(s["training_file"])

        if not same_image:
            for layer in self.viewer.layers:
                layer.visible = False
            self._replace_layer("Training image")
            self.viewer.add_image(self.training_image, name="Training image", colormap="grey",
                                  blending="additive")
        elif "Original" not in self.viewer.layers:
            self.viewer.add_image(self.training_image, name="Original", colormap="grey",
                                  blending="additive")

        self.background_shapes = self.viewer.add_shapes(
            shape_type="ellipse", name="Background (training, optional)",
            edge_color="red", face_color="transparent", edge_width=2)
        self.nuclei_shapes = self.viewer.add_shapes(
            shape_type="ellipse", name="Nuclei (training)",
            edge_color="lime", face_color="transparent", edge_width=2)
        self.viewer.layers.selection.active = self.nuclei_shapes
        self.nuclei_shapes.mode = "add_ellipse"
        self.training_key = (os.path.abspath(s["training_file"]), s["output_folder"])
        self.nuclei_points = self.background_points = None
        self.viewer.reset_view()
        print("Draw ellipses over as many nuclei as possible in 'Nuclei (training)'. Optionally, "
              "select 'Background (training, optional)' and draw over tissue that is not nuclei "
              "(used by the SVM). Then press 3.")
        self.status.setText("Draw ellipses over nuclei in 'Nuclei (training)' (and optionally over "
                            "background in 'Background (training, optional)'), then press 3.")
        return False

    def _remove_training_layers(self):
        for layer in (self.nuclei_shapes, self.background_shapes):
            if layer is not None and layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        self._replace_layer("Training image")
        self.nuclei_shapes = self.background_shapes = None

    def _points_from_drawing(self, s):
        """Training points from the drawn ellipses; saved to the output folder."""
        nuclei = nh.points_in_shapes(self.nuclei_shapes.data, self.training_image)
        if not nuclei:
            raise UserError("No nuclei drawn yet: draw at least one ellipse in the "
                            "'Nuclei (training)' layer, then press 3.")
        background = nh.points_in_shapes(self.background_shapes.data, self.training_image)
        print(f"Drawn: {len(self.nuclei_shapes.data)} nuclei, "
              f"{len(self.background_shapes.data)} background ellipses.")
        nh.save_training_points(nuclei, background, self._stem(s["training_file"], s["output_folder"]))
        return np.array(nuclei), np.array(background).reshape(-1, 3)

    # ---- step 3: detection, counting, export ---------------------------

    def run_detection(self):
        self._guard(self._run_detection)

    def _run_detection(self):
        s = self.settings()
        self._check_inputs(s, need_training=True)
        training_key = (os.path.abspath(s["training_file"]), s["output_folder"])

        # Training points: from the drawing in progress, or loaded / drawn now.
        if self._drawing() and self.training_key != training_key:
            print("The training image or the output folder changed: the drawing is discarded.")
            self._remove_training_layers()
        if self._drawing():
            self.nuclei_points, self.background_points = self._points_from_drawing(s)
        elif self.nuclei_points is None or self.training_key != training_key:
            if not self._run_training():
                return  # the user has to draw first

        nuclei_points, background_points = self.nuclei_points, self.background_points
        need_tissue = self.image_key != self._tissue_key(s)
        stem = self._stem(s["input_file"], s["output_folder"])
        print(f"\n=== 3. Detect, count and save: {os.path.basename(s['input_file'])} ===")

        def work():
            tissue = self._find_tissue(s) if need_tissue else None
            image, tissue_image, tissue_mask = tissue or (self.image, self.tissue_image,
                                                          self.tissue_mask)
            probability = nh.compute_nuclei_probability(
                tissue_image, tissue_mask, nuclei_points, background_points,
                classifier=s["classifier"],
                bandwidth=s["bandwidth"],
                svm_C=s["svm_C"],
                svm_nu=s["svm_nu"],
                max_training_points=s["max_training_points"],
                border=s["step"],
            )
            labels, nuclei_df, summary = nh.count_nuclei(
                probability, tissue_mask,
                pixel_size=(s["r_X"], s["r_Y"]),
                threshold=s["nuclei_threshold"],
                min_area_um2=s["min_nucleus_area"],
                max_area_um2=s["max_nucleus_area"],
                split_touching=s["split_touching"],
                nuclei_diameter_um=s["nuclei_diameter"],
            )
            nh.export_output_tiff(image, tissue_image, probability, labels, stem)
            nh.export_nuclei_table(nuclei_df, summary, stem)
            settings_path = stem + "_settings.json"
            with open(settings_path, "w", encoding="utf-8") as file:
                json.dump({"app": f"{APP_NAME} {APP_VERSION}",
                           "date": datetime.now().isoformat(timespec="seconds"),
                           "n_nuclei_training_points": int(len(nuclei_points)),
                           "n_background_training_points": int(len(background_points)),
                           **s}, file, indent=2)
            print(f"Settings saved at: {settings_path}")
            return tissue, probability, labels, summary

        def done(result):
            tissue, probability, labels, summary = result
            if tissue is not None:
                self._store_tissue(s, tissue)
                self._show_tissue()
            self._show_results(probability, labels)
            self.status.setText(
                f"{summary['nuclei_count']} nuclei, {summary['nuclei_per_mm2']:.0f} nuclei/mm² of "
                f"tissue (threshold {summary['threshold']:.3f}). Saved to {s['output_folder']}. "
                "Change the settings and press 3 again to recount.")

        self._start(work, done, "Detecting and counting the nuclei…")

    def _show_results(self, probability, labels):
        for name in ("Nuclei probability", "Nuclei (counted)"):
            self._replace_layer(name)
        self.viewer.add_image(probability, name="Nuclei probability", colormap="green",
                              blending="additive", contrast_limits=(0, 1))
        self.viewer.add_labels(labels, name="Nuclei (counted)")
        if "Tissue" in self.viewer.layers:
            self.viewer.layers["Tissue"].visible = False
        for layer in (self.nuclei_shapes, self.background_shapes):
            if layer is not None and layer in self.viewer.layers:
                layer.visible = False
                self.viewer.layers.move(self.viewer.layers.index(layer), len(self.viewer.layers))
        if "Original" in self.viewer.layers:
            self.viewer.layers["Original"].visible = True


class UserError(Exception):
    """An error the user can fix (shown without a traceback)."""


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def _smoke_test():
    """Import everything the app needs and exit (used to check a packaged build)."""
    import napari_builtins  # noqa: F401  - napari's readers/writers
    from sklearn.neighbors import KernelDensity  # noqa: F401
    from sklearn.svm import SVC  # noqa: F401

    probability = nh.compute_nuclei_probability(
        np.full((20, 20, 3), 100, dtype=np.uint8), np.ones((20, 20), dtype=bool),
        np.full((10, 3), 100), classifier="kde", border=0)
    assert probability.max() == 1.0
    print(f"{APP_NAME} {APP_VERSION} smoke test OK (napari {napari.__version__}).")


def main():
    # A windowed (no console) build has no stdout/stderr; some libraries write to them.
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w"))

    if "--smoke-test" in sys.argv:
        # Never let a windowed build show an error dialog here: write the log and exit.
        try:
            _smoke_test()
            status, report = 0, "OK\n"
        except BaseException:  # noqa: BLE001
            status, report = 1, traceback.format_exc()
        with open("smoke_test.log", "w", encoding="utf-8") as file:
            file.write(report)
        print(report)
        sys.exit(status)

    viewer = napari.Viewer(title=f"{APP_NAME} {APP_VERSION}")
    panel = SegmentationPanel(viewer)
    stream = LogStream(sys.stdout)
    stream.text_written.connect(panel.append_log, Qt.QueuedConnection)
    sys.stdout = stream
    viewer.window.add_dock_widget(panel, name=APP_NAME, area="right")
    print(f"{APP_NAME} {APP_VERSION} (napari {napari.__version__}).\n"
          "Choose the input image and the settings, then run the steps 1-2-3.")
    napari.run()


if __name__ == "__main__":
    main()
