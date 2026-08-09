"""Spectral Angle Mapper (SAM) for pixel-wise mineral identification.

Compares a single pixel's spectral signature against a reference mineral
spectral library (Cuprite_GT_nEnd12.mat) and ranks minerals by spectral
similarity. This module has no Streamlit dependency.
"""

from pathlib import Path
from typing import BinaryIO, Union

import numpy as np
import scipy.io

FilePath = Union[str, Path, BinaryIO]


def load_reference_library(filepath: FilePath):
    """Load the Cuprite ground-truth reference spectral library.

    Reads the full 224-band reference spectra (M), the 1-indexed band
    selection mask (slctBnds) that produced the 188-band main dataset,
    the mineral names (cood), and the wavelengths, then subsets M and
    the wavelengths down to those same 188 bands so the library lines up
    band-for-band with the hyperspectral cube.

    Args:
        filepath: Path to Cuprite_GT_nEnd12.mat (or a compatible file with
            the same M / slctBnds / cood / waveLength fields).

    Returns:
        A tuple of (reference_library, mineral_names, wavelengths):
            reference_library: (188, n_minerals) array of reference
                spectra, one column per mineral.
            mineral_names: list of mineral name strings (from "cood"),
                in the same column order as reference_library.
            wavelengths: (188,) array of wavelengths (um) for the
                selected bands.
    """
    mat_data = scipy.io.loadmat(filepath)

    full_spectra = mat_data["M"]
    selected_bands = mat_data["slctBnds"].flatten()
    mineral_labels = mat_data["cood"].flatten()
    full_wavelengths = mat_data["waveLength"].flatten()

    # slctBnds holds 1-indexed (MATLAB-style) band positions.
    band_indices = selected_bands.astype(int) - 1

    reference_library = full_spectra[band_indices, :]
    wavelengths = full_wavelengths[band_indices]
    mineral_names = [str(np.asarray(label).flatten()[0]) for label in mineral_labels]

    return reference_library, mineral_names, wavelengths


def spectral_angle_mapper(pixel_spectrum: np.ndarray, reference_library: np.ndarray):
    """Compute the spectral angle and similarity to every reference mineral.

    For each mineral column in reference_library: L2-normalize both the
    pixel spectrum and the reference spectrum, then take the angle between
    them (arccos of their dot product). A smaller angle means a closer
    spectral match.

    Args:
        pixel_spectrum: 1D array of per-band values for one pixel, with
            the same number of bands as reference_library has rows.
        reference_library: (n_bands, n_minerals) array of reference
            spectra, one column per mineral.

    Returns:
        A list of (angle_radians, similarity_percent) tuples, one per
        mineral, in the same column order as reference_library.
        Similarity (%) = (1 - angle / pi) * 100, so higher is a better
        match.
    """
    pixel = pixel_spectrum.astype(np.float64)
    pixel_norm = np.linalg.norm(pixel)
    pixel_unit = pixel / pixel_norm if pixel_norm > 0 else pixel

    n_minerals = reference_library.shape[1]
    results = []

    for i in range(n_minerals):
        reference = reference_library[:, i].astype(np.float64)
        reference_norm = np.linalg.norm(reference)
        reference_unit = reference / reference_norm if reference_norm > 0 else reference

        # Clip guards against floating-point drift pushing the cosine
        # slightly outside [-1, 1], which would make arccos return NaN.
        cosine = np.clip(np.dot(pixel_unit, reference_unit), -1.0, 1.0)
        angle = float(np.arccos(cosine))
        similarity = (1 - angle / np.pi) * 100

        results.append((angle, similarity))

    return results


def get_top_matches(
    pixel_spectrum: np.ndarray,
    reference_library: np.ndarray,
    mineral_names: list,
    top_n: int = 5,
):
    """Rank minerals by spectral similarity to a pixel and return the top N.

    Args:
        pixel_spectrum: 1D array of per-band values for one pixel.
        reference_library: (n_bands, n_minerals) reference spectra.
        mineral_names: mineral name for each reference_library column, in
            the same order (as returned by load_reference_library).
        top_n: number of top matches to return.

    Returns:
        A list of (mineral_name, similarity_percent) tuples, sorted by
        similarity descending, e.g. [("Quartz", 97.3), ("Kaolinite", 94.8)].
    """
    sam_results = spectral_angle_mapper(pixel_spectrum, reference_library)
    named_matches = [
        (name, similarity) for name, (_, similarity) in zip(mineral_names, sam_results)
    ]
    named_matches.sort(key=lambda match: match[1], reverse=True)
    return named_matches[:top_n]


def get_best_match(
    pixel_spectrum: np.ndarray,
    reference_library: np.ndarray,
    mineral_names: list,
):
    """Find the single best-matching mineral and its reference spectrum.

    Reuses spectral_angle_mapper's unmodified per-mineral results and picks
    the one with the highest similarity (equivalently, the smallest angle)
    - the same criterion get_top_matches already ranks by, just narrowed to
    the single best result plus its reference spectrum for display.

    Args:
        pixel_spectrum: 1D array of per-band values for one pixel.
        reference_library: (n_bands, n_minerals) reference spectra.
        mineral_names: mineral name for each reference_library column, in
            the same order (as returned by load_reference_library).

    Returns:
        A tuple (name, angle_radians, similarity_percent, reference_spectrum)
        for the best-matching mineral, where reference_spectrum is that
        mineral's own (n_bands,) column from reference_library.
    """
    sam_results = spectral_angle_mapper(pixel_spectrum, reference_library)
    best_index = max(range(len(sam_results)), key=lambda i: sam_results[i][1])
    best_angle, best_similarity = sam_results[best_index]
    best_name = mineral_names[best_index]
    best_reference_spectrum = reference_library[:, best_index]

    return best_name, best_angle, best_similarity, best_reference_spectrum
