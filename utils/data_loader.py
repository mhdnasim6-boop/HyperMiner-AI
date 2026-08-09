"""Loading utilities for MATLAB (.mat) hyperspectral datasets.

Supports the hyperspectral benchmark datasets distributed as MATLAB files
with a flattened spectral matrix (e.g. ``Cuprite_data_R188.mat``), where the
data is stored under the following fields:

    Y      -- spectral data, shape (nBand, nRow * nCol)
    nRow   -- number of image rows (height)
    nCol   -- number of image columns (width)
    nBand  -- number of spectral bands

Each row of ``Y`` holds one spectral band flattened in column-major order
(MATLAB's native flattening: image rows vary fastest), matching how MATLAB
builds this matrix via ``reshape(cube(:, :, b), 1, [])``. This module has no
Streamlit dependency so it can be reused or tested independently of the UI.
"""

from pathlib import Path
from typing import Any, BinaryIO, Union

import numpy as np
import scipy.io

REQUIRED_KEYS = ("Y", "nRow", "nCol", "nBand")

FilePath = Union[str, Path, BinaryIO]


def load_hyperspectral_cube(filepath: FilePath) -> np.ndarray:
    """Load a hyperspectral .mat file into a (height, width, bands) cube.

    Args:
        filepath: Path to a .mat file, or a file-like object such as a
            Streamlit ``UploadedFile``.

    Returns:
        The hyperspectral data cube as a NumPy array of shape
        (height, width, bands).

    Raises:
        KeyError: If the file is missing one of the required fields
            (Y, nRow, nCol, nBand).
        ValueError: If the size of Y does not match nRow * nCol * nBand.
    """
    mat_data = scipy.io.loadmat(filepath)

    missing_keys = [key for key in REQUIRED_KEYS if key not in mat_data]
    if missing_keys:
        raise KeyError(
            f"File is missing required field(s): {', '.join(missing_keys)}"
        )

    n_row = int(np.squeeze(mat_data["nRow"]))
    n_col = int(np.squeeze(mat_data["nCol"]))
    n_band = int(np.squeeze(mat_data["nBand"]))
    spectral_data = mat_data["Y"]

    expected_size = n_row * n_col * n_band
    if spectral_data.size != expected_size:
        raise ValueError(
            f"'Y' has {spectral_data.size} elements, expected {expected_size} "
            f"for nRow={n_row}, nCol={n_col}, nBand={n_band}."
        )

    if spectral_data.shape == (n_row * n_col, n_band):
        spectral_data = spectral_data.T
    elif spectral_data.shape != (n_band, n_row * n_col):
        spectral_data = spectral_data.reshape(n_band, n_row * n_col)

    # Y's pixel axis is flattened column-major per band (row varies fastest),
    # so split it as (band, col, row) under NumPy's default C order and then
    # move the axes into (row, col, band) = (height, width, bands).
    cube = spectral_data.reshape(n_band, n_col, n_row).transpose(2, 1, 0)
    return cube


def get_dataset_info(cube: np.ndarray) -> dict[str, Any]:
    """Summarize the dimensions and type of a hyperspectral cube.

    Args:
        cube: Hyperspectral cube of shape (height, width, bands).

    Returns:
        A dictionary with height, width, band count, dtype, and shape.
    """
    height, width, bands = cube.shape
    return {
        "height": height,
        "width": width,
        "bands": bands,
        "dtype": str(cube.dtype),
        "shape": cube.shape,
    }
