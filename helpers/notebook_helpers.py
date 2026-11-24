"""Helper functions for the brightfield nuclei segmentation notebook.

Pipeline: load an RGB image, find the stained tissue (ROI), learn the nuclei
colour from nuclei (and optionally background) drawn in napari, score every
tissue pixel with a kernel density estimate or a support vector machine,
threshold and count the nuclei, export the results.
"""

import colorsys
import csv
import os

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.measure import regionprops_table
from skimage.morphology import remove_small_holes, remove_small_objects
from skimage.segmentation import relabel_sequential, watershed
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, OneClassSVM


__all__ = [
    "add_training_layers",
    "classify_points",
    "collect_training_points",
    "compute_nuclei_probability",
    "count_nuclei",
    "csv_to_matrix",
    "ellipse_pixels",
    "export_nuclei_table",
    "export_output_tiff",
    "find_tissue_roi",
    "load_rgb_image",
    "load_training_points",
    "painted_training_points",
    "plot_training_points",
    "points_in_mask",
    "reload_helpers",
    "rgb_to_hsv",
    "save_training_points",
    "view_nuclei",
    "view_roi",
]

CHANNEL_NAMES = ("RED", "GREEN", "BLUE")


def reload_helpers():
    """Reload this module and re-import all public names into the caller's globals."""
    import importlib
    import sys

    import helpers.notebook_helpers as _mod
    importlib.reload(_mod)
    caller_globals = sys._getframe(1).f_globals
    for name in _mod.__all__:
        caller_globals[name] = getattr(_mod, name)
    print("Helper functions loaded from helpers/notebook_helpers.py")


# --------------------------------------------------------------------------
# Generic utilities
# --------------------------------------------------------------------------

def ellipse_pixels(center, semi_axes, rotation, image_shape):
    """Return the [row, col] coordinates of the pixels inside an ellipse."""
    y, x = np.meshgrid(np.arange(image_shape[1]), np.arange(image_shape[0]), indexing='xy')
    cos_theta = np.cos(rotation)
    sin_theta = np.sin(rotation)

    x_rot = cos_theta * (x - center[0]) + sin_theta * (y - center[1])
    y_rot = -sin_theta * (x - center[0]) + cos_theta * (y - center[1])

    mask = (x_rot / semi_axes[0])**2 + (y_rot / semi_axes[1])**2 <= 1
    return np.column_stack(np.where(mask))


def rgb_to_hsv(rgb_array):
    """Convert an (N, 3) RGB array to HSV (H in degrees, S and V in percent)."""
    hsv_list = []
    for rgb in rgb_array:
        r, g, b = rgb
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        hsv_list.append([h * 360, s * 100, v * 100])
    return np.array(hsv_list)


def csv_to_matrix(file_path):
    """Read a CSV file into a list of rows (numeric values as int)."""
    matrix = []
    with open(file_path, 'r') as file:
        reader = csv.reader(file)
        for row in reader:
            matrix.append([int(value) if value.replace('.', '', 1).isdigit() else value for value in row])
    return matrix


def classify_points(cloud_points, test_points, bandwidth=1.0):
    """Probability density of each test point under a Gaussian KDE of the cloud points."""
    kde = KernelDensity(bandwidth=bandwidth, kernel='gaussian')
    kde.fit(cloud_points)
    log_density = kde.score_samples(test_points)
    return np.exp(log_density)


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------

def load_rgb_image(file_path):
    """Load an RGB image as a (H, W, 3) array; returns (array, file stem)."""
    stem = os.path.splitext(os.path.basename(file_path))[0]
    array = np.array(Image.open(file_path))
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError(f"{file_path}: expected an RGB image, got an array of shape {array.shape}.")
    array = array[:, :, :3]  # drop the alpha channel, if any
    print(f"{os.path.basename(file_path)}: {array.shape}")
    return array, stem


# --------------------------------------------------------------------------
# Tissue ROI
# --------------------------------------------------------------------------

def find_tissue_roi(image, tissue_channel=2, reference_channel=1, step=5, delta=30,
                    holes_threshold=100000, island_threshold=1000):
    """Find the stained tissue of an RGB image.

    A (2*step)-wide window is moved in steps of ``step`` pixels; a block is
    tissue when its mean ``tissue_channel`` exceeds its mean
    ``reference_channel`` by at least ``delta`` (channels: 0 red, 1 green,
    2 blue). Holes smaller than ``holes_threshold`` px are filled and islands
    smaller than ``island_threshold`` px are removed.

    Returns (tissue_image, tissue_mask): the image with everything outside the
    tissue set to 0, and the boolean tissue mask.
    """
    mask_image = np.zeros(image.shape[:2])
    for i in range(1 + step, image.shape[0], step):
        for j in range(1 + step, image.shape[1], step):
            window = image[i - step:i + step, j - step:j + step]
            if np.mean(window[:, :, tissue_channel]) >= delta + np.mean(window[:, :, reference_channel]):
                mask_image[i:i + step, j:j + step] = 1

    mask = remove_small_holes(mask_image.astype(bool), area_threshold=holes_threshold, connectivity=1)
    mask = remove_small_objects(mask, min_size=island_threshold, connectivity=1)

    tissue_image = image * np.stack([mask] * 3, axis=2)
    print(f"Tissue: {100.0 * mask.mean():.1f} % of the image "
          f"({CHANNEL_NAMES[tissue_channel]} over {CHANNEL_NAMES[reference_channel]} by >= {delta}).")
    return tissue_image, mask


def view_roi(image, tissue_mask, napari_module):
    """Show the image and its tissue mask in napari."""
    viewer = napari_module.Viewer()
    viewer.add_image(image, name='Original', colormap='grey', blending='additive')
    viewer.add_image(tissue_mask, name='Tissue', colormap='green', blending='additive')
    return viewer


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

NUCLEI_PAINT_COLOUR = 'lime'
BACKGROUND_PAINT_COLOUR = 'red'


def add_training_layers(viewer, image_shape, brush_size=10, nuclei_name='Nuclei',
                        background_name='Background (optional)'):
    """Add the two paint layers used for training to a napari viewer.

    Nuclei are painted in green, background tissue (optional) in red, with the
    paint brush. Returns (nuclei_layer, background_layer); the nuclei layer is
    selected, in paint mode.
    """
    from napari.utils.colormaps import DirectLabelColormap

    layers = []
    for name, colour in ((background_name, BACKGROUND_PAINT_COLOUR),
                         (nuclei_name, NUCLEI_PAINT_COLOUR)):
        layer = viewer.add_labels(np.zeros(image_shape[:2], dtype=np.uint8), name=name, opacity=0.6,
                                  colormap=DirectLabelColormap(color_dict={None: 'transparent',
                                                                           1: colour}))
        layer.selected_label = 1
        layer.brush_size = brush_size
        layer.mode = 'paint'
        layers.append(layer)
    background_layer, nuclei_layer = layers
    viewer.layers.selection.active = nuclei_layer
    return nuclei_layer, background_layer


def points_in_mask(mask, image):
    """RGB values (N, 3) of the image pixels where ``mask`` is non-zero (painted)."""
    return np.asarray(image)[np.asarray(mask) > 0][:, :3]


def painted_training_points(nuclei_mask, background_mask, image):
    """Training points from the painted masks: (nuclei_points, background_points).

    A pixel painted in both layers counts as nucleus only.
    """
    nuclei = np.asarray(nuclei_mask) > 0
    background = (np.asarray(background_mask) > 0) & ~nuclei
    return points_in_mask(nuclei, image), points_in_mask(background, image)


def _save_points(points, path):
    with open(path, 'w', newline='') as csvfile:
        csv.writer(csvfile).writerows(points)


def load_training_points(training_stem):
    """Saved training points of ``training_stem``, or None if there are none.

    Reads ``<training_stem>_training_points.csv`` (or the older
    ``<training_stem>_yes_points.csv``) and, if it exists,
    ``<training_stem>_background_points.csv``. Returns
    (nuclei_points, background_points); background_points has 0 rows when
    there is no background file.
    """
    background_path = training_stem + '_background_points.csv'
    for saved_path in (training_stem + '_training_points.csv', training_stem + '_yes_points.csv'):
        if os.path.exists(saved_path):
            nuclei_points = np.array(csv_to_matrix(saved_path))
            background_points = (np.array(csv_to_matrix(background_path)).reshape(-1, 3)
                                 if os.path.exists(background_path) else np.empty((0, 3)))
            print(f"{len(nuclei_points)} nuclei training points loaded from {saved_path}, "
                  f"{len(background_points)} background points"
                  f"{' from ' + background_path if len(background_points) else ''}.")
            return nuclei_points, background_points
    return None


def save_training_points(nuclei_points, background_points, training_stem):
    """Save the training points to ``<training_stem>_training_points.csv`` and
    ``<training_stem>_background_points.csv`` (removed when there is no background)."""
    nuclei_path = training_stem + '_training_points.csv'
    background_path = training_stem + '_background_points.csv'
    _save_points(nuclei_points, nuclei_path)
    print(f"{len(nuclei_points)} nuclei training points saved to {nuclei_path}.")
    if len(background_points):
        _save_points(background_points, background_path)
        print(f"{len(background_points)} background points saved to {background_path}.")
    elif os.path.exists(background_path):
        os.remove(background_path)  # stale background of an earlier training


def collect_training_points(train_image, training_stem, use_saved, napari_module, settings):
    """RGB values of the nuclei pixels (and optional background pixels) used for training.

    With ``use_saved`` and an existing ``<training_stem>_training_points.csv``
    (or the older ``<training_stem>_yes_points.csv``) the saved points are
    reused, with ``<training_stem>_background_points.csv`` if it exists.
    Otherwise napari opens with two paint layers: with the brush, paint over
    as many nuclei as possible in "Nuclei" (green) and, optionally, over
    tissue that is not nuclei in "Background (optional)" (red), then close
    the window. The points are saved to those CSV files (overwriting them).

    Returns (nuclei_points, background_points); background_points has 0 rows
    when no background was painted.
    """
    if use_saved:
        saved = load_training_points(training_stem)
        if saved is not None:
            return saved

    settings.application.ipy_interactive = False
    viewer = napari_module.Viewer()
    viewer.add_image(train_image, name='Original', colormap='grey', blending='additive')
    nuclei_layer, background_layer = add_training_layers(viewer, train_image.shape)
    napari_module.run()  # blocks until the window is closed
    settings.application.ipy_interactive = True

    nuclei_points, background_points = painted_training_points(nuclei_layer.data,
                                                                background_layer.data, train_image)
    if not len(nuclei_points):
        raise RuntimeError("No nuclei were painted: paint over at least one nucleus in the 'Nuclei' "
                           "layer before closing napari.")
    print(f"Painted: {len(nuclei_points)} nuclei pixels, {len(background_points)} background pixels.")

    save_training_points(nuclei_points, background_points, training_stem)
    return nuclei_points, background_points


def plot_training_points(nuclei_points, background_points=None):
    """Scatter plots of the training points in the RG, RB and GB planes (background as grey x)."""
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (a, b) in zip(axs, [(0, 1), (0, 2), (1, 2)]):
        if background_points is not None and len(background_points):
            ax.scatter(background_points[:, a], background_points[:, b], c='grey', marker='x',
                       alpha=0.3, label='Background')
        ax.scatter(nuclei_points[:, a], nuclei_points[:, b], c=nuclei_points / 255, label='Nuclei')
        ax.set_xlim((0, 256))
        ax.set_xlabel(CHANNEL_NAMES[a])
        ax.set_ylim((0, 256))
        ax.set_ylabel(CHANNEL_NAMES[b])
    if background_points is not None and len(background_points):
        axs[0].legend()
    plt.show()
    return fig, axs


# --------------------------------------------------------------------------
# Nuclei detection and counting
# --------------------------------------------------------------------------

def _colour_features(rgb):
    """SVM features of RGB colours (0-255): HSV as a cone, (S cos H, S sin H, V).

    Hue is circular (red sits at both 0 and 1), so it enters as an angle; scaled
    by the saturation, the hue of near-grey pixels, which is noise, counts little.
    """
    hsv = mcolors.rgb_to_hsv(np.clip(np.asarray(rgb, dtype=float) / 255.0, 0, 1))
    angle = 2 * np.pi * hsv[:, 0]
    return np.column_stack([hsv[:, 1] * np.cos(angle), hsv[:, 1] * np.sin(angle), hsv[:, 2]])


def _subsample(points, max_points, rng):
    if max_points is None or len(points) <= max_points:
        return points
    return points[rng.choice(len(points), size=max_points, replace=False)]


def _fit_colour_model(nuclei_points, background_points, classifier, bandwidth, svm_nu, svm_C,
                      max_training_points):
    """Fit the nuclei colour model; returns (score function of RGB colours, description)."""
    nuclei_points = np.asarray(nuclei_points, dtype=float)
    background_points = (np.asarray(background_points, dtype=float).reshape(-1, 3)
                         if background_points is not None else np.empty((0, 3)))

    if classifier == 'kde':
        kde = KernelDensity(bandwidth=bandwidth, kernel='gaussian').fit(nuclei_points)
        return (lambda colours: np.exp(kde.score_samples(colours)),
                f"KDE of {len(nuclei_points)} nuclei points (bandwidth {bandwidth})")

    if classifier != 'svm':
        raise ValueError(f"classifier must be 'kde' or 'svm', not {classifier!r}.")

    rng = np.random.default_rng(0)
    nuclei_train = _subsample(nuclei_points, max_training_points, rng)

    if len(background_points):
        # Two-class SVM: nuclei against the drawn background.
        background_train = _subsample(background_points, max_training_points, rng)
        X = np.vstack([_colour_features(nuclei_train), _colour_features(background_train)])
        y = np.concatenate([np.ones(len(nuclei_train)), np.zeros(len(background_train))])
        scaler = StandardScaler().fit(X)
        clf = SVC(kernel='rbf', C=svm_C, gamma='scale', probability=True,
                  class_weight='balanced', random_state=0).fit(scaler.transform(X), y)
        nuclei_column = list(clf.classes_).index(1.0)
        return (lambda colours: clf.predict_proba(scaler.transform(_colour_features(colours)))[:, nuclei_column],
                f"two-class SVM, {len(nuclei_train)} nuclei vs {len(background_train)} background points "
                f"(C {svm_C}; {clf.n_support_.sum()} support vectors)")

    # One-class SVM: the boundary of the nuclei colours only.
    X = _colour_features(nuclei_train)
    scaler = StandardScaler().fit(X)
    clf = OneClassSVM(kernel='rbf', nu=svm_nu, gamma='scale').fit(scaler.transform(X))
    spread = float(np.std(clf.decision_function(scaler.transform(X)))) or 1.0

    def score(colours):
        distance = clf.decision_function(scaler.transform(_colour_features(colours)))
        return 1.0 / (1.0 + np.exp(-distance / spread))  # 0.5 = SVM boundary

    return (score, f"one-class SVM of {len(nuclei_train)} nuclei points (nu {svm_nu}; "
                   "no background drawn)")


def compute_nuclei_probability(tissue_image, tissue_mask, nuclei_points, background_points=None,
                               classifier='kde', bandwidth=20.0, svm_nu=0.1, svm_C=1.0,
                               max_training_points=5000, border=5, chunk_size=20000, progress=None):
    """Nuclei probability map of the tissue (0-1).

    ``classifier``:
    - 'kde': density of a Gaussian KDE (``bandwidth``, in RGB units) of the
      nuclei colours, divided by the highest density in the image (1 = best match).
    - 'svm' with background points: two-class SVM (``svm_C``), nuclei against
      background; the value is the probability of being a nucleus.
    - 'svm' without background points: one-class SVM (``svm_nu``) around the
      nuclei colours; 0.5 is the SVM boundary, higher = further inside.
    For the SVM, at most ``max_training_points`` random points per class are used.

    Every distinct colour is scored once. The first ``border`` rows and columns,
    and the pixels outside the tissue, are 0.
    """
    score, description = _fit_colour_model(nuclei_points, background_points, classifier, bandwidth,
                                           svm_nu, svm_C, max_training_points)
    print(f"Colour model: {description}.")

    selected = np.zeros(tissue_mask.shape, dtype=bool)
    selected[border:, border:] = tissue_mask[border:, border:] > 0
    coords = np.nonzero(selected)
    colours, inverse = np.unique(tissue_image[coords][:, :3], axis=0, return_inverse=True)
    colours = colours.astype(float)
    print(f"{len(inverse)} tissue pixels, {len(colours)} distinct colours to score.")

    colour_scores = np.empty(len(colours))
    starts = range(0, len(colours), chunk_size)
    if progress is not None:
        starts = progress(starts, desc="Scoring colours")
    for start in starts:
        stop = start + chunk_size
        colour_scores[start:stop] = score(colours[start:stop])

    probability = np.zeros(tissue_mask.shape)
    probability[coords] = colour_scores[inverse.reshape(-1)]
    if classifier == 'kde' and probability.max() > 0:
        probability /= probability.max()
    return probability


def count_nuclei(probability, tissue_mask, pixel_size=(1.0, 1.0), threshold='otsu',
                 min_area_um2=10.0, max_area_um2=None, split_touching=True,
                 nuclei_diameter_um=8.0):
    """Threshold the nuclei probability map, label the nuclei and measure them.

    ``threshold``: 'otsu' (computed on the tissue pixels with probability > 0)
    or a number in 0-1. Nuclei smaller than ``min_area_um2`` or larger than
    ``max_area_um2`` (None = no limit) are discarded. With ``split_touching``,
    touching nuclei are separated by a distance-transform watershed whose seeds
    are at least half a ``nuclei_diameter_um`` apart.

    Returns (nuclei_labels, nuclei_df, summary): the label image, one row per
    nucleus, and a dict with the count and the density per mm2 of tissue.
    """
    r_x, r_y = pixel_size
    pixel_area_um2 = r_x * r_y

    if threshold == 'otsu':
        values = probability[tissue_mask & (probability > 0)]
        threshold_value = float(threshold_otsu(values)) if values.size else 1.0
    else:
        threshold_value = float(threshold)
    binary = (probability >= threshold_value) & tissue_mask
    min_area_px = max(1, int(round(min_area_um2 / pixel_area_um2)))
    binary = remove_small_holes(binary, area_threshold=min_area_px)

    if split_touching:
        distance = ndi.distance_transform_edt(binary, sampling=(r_y, r_x))
        min_distance_px = max(1, int(round(nuclei_diameter_um / 2 / max(r_x, r_y))))
        peaks = peak_local_max(distance, min_distance=min_distance_px, labels=ndi.label(binary)[0],
                               exclude_border=False)
        markers = np.zeros(binary.shape, dtype=np.int32)
        markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
        labels = watershed(-distance, markers, mask=binary)
    else:
        labels = ndi.label(binary)[0]

    areas_px = np.bincount(labels.ravel())
    too_small = areas_px * pixel_area_um2 < min_area_um2
    too_large = areas_px * pixel_area_um2 > max_area_um2 if max_area_um2 is not None else np.zeros_like(too_small)
    discard = too_small | too_large
    discard[0] = False
    labels[discard[labels]] = 0
    labels = relabel_sequential(labels)[0].astype(np.int32)

    props = regionprops_table(labels, intensity_image=probability,
                              properties=('label', 'area', 'centroid', 'equivalent_diameter_area',
                                          'eccentricity', 'intensity_mean'))
    nuclei_df = pd.DataFrame({
        'label': props['label'],
        'area_px': props['area'],
        'area_um2': props['area'] * pixel_area_um2,
        'equivalent_diameter_um': props['equivalent_diameter_area'] * np.sqrt(pixel_area_um2),
        'centroid_x_um': props['centroid-1'] * r_x,
        'centroid_y_um': props['centroid-0'] * r_y,
        'eccentricity': props['eccentricity'],
        'mean_probability': props['intensity_mean'],
    })

    tissue_area_mm2 = tissue_mask.sum() * pixel_area_um2 / 1e6
    summary = {
        'nuclei_count': len(nuclei_df),
        'threshold': threshold_value,
        'tissue_area_mm2': tissue_area_mm2,
        'nuclei_per_mm2': len(nuclei_df) / tissue_area_mm2 if tissue_area_mm2 > 0 else float('nan'),
        'mean_area_um2': nuclei_df['area_um2'].mean() if len(nuclei_df) else float('nan'),
    }
    print(f"Threshold {threshold_value:.3f}: {summary['nuclei_count']} nuclei in "
          f"{tissue_area_mm2:.4f} mm2 of tissue ({summary['nuclei_per_mm2']:.0f} nuclei/mm2).")
    return labels, nuclei_df, summary


def view_nuclei(image, tissue_image, probability, nuclei_labels, napari_module):
    """Show the original image, the tissue, the nuclei probability and the counted nuclei in napari."""
    viewer = napari_module.Viewer()
    viewer.add_image(image, name='Original', colormap='grey', blending='additive')
    viewer.add_image(tissue_image, name='Tissue', colormap='grey', blending='additive', visible=False)
    viewer.add_image(probability, name='Nuclei probability', colormap='green', blending='additive')
    viewer.add_labels(nuclei_labels, name='Nuclei')
    return viewer


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------

def export_output_tiff(image, tissue_image, probability, nuclei_labels, stem):
    """Save ``<stem>_output.tiff``: P1 original, P2 tissue, P3 nuclei probability, P4 nuclei labels."""
    output_path = stem + "_output.tiff"
    pages = [Image.fromarray(image), Image.fromarray(tissue_image),
             Image.fromarray(probability.astype(np.float32)), Image.fromarray(nuclei_labels.astype(np.int32))]
    pages[0].save(output_path, save_all=True, append_images=pages[1:])
    print(f"TIFF file saved at: {output_path}")
    return output_path


def export_nuclei_table(nuclei_df, summary, stem):
    """Save ``<stem>_nuclei.csv`` (one row per nucleus) and ``<stem>_nuclei_summary.csv``."""
    table_path = stem + "_nuclei.csv"
    summary_path = stem + "_nuclei_summary.csv"
    nuclei_df.to_csv(table_path, index=False)
    pd.DataFrame([{'image': stem, **summary}]).to_csv(summary_path, index=False)
    print(f"Nuclei table saved at: {table_path}")
    print(f"Summary saved at: {summary_path}")
    return table_path, summary_path
