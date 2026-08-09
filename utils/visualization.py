"""Visualization utilities for hyperspectral data cubes.

Provides false-color compositing and spectral signature plotting. This
module has no Streamlit dependency beyond returning Plotly figures, so the
figures can be displayed by any caller.
"""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Band indices (0-based) used to build the Cuprite false color composite.
RED_BAND_INDEX = 60
GREEN_BAND_INDEX = 30
BLUE_BAND_INDEX = 10


def normalize_band(band: np.ndarray) -> np.ndarray:
    """Normalize a single spectral band to the 0-255 range.

    Args:
        band: 2D array of raw values for one band.

    Returns:
        The band rescaled to 0-255 as uint8. A constant band (max == min)
        is returned as all zeros to avoid dividing by zero.
    """
    band = band.astype(np.float64)
    band_min = band.min()
    band_range = band.max() - band_min

    if band_range == 0:
        return np.zeros(band.shape, dtype=np.uint8)

    normalized = (band - band_min) / band_range * 255.0
    return normalized.astype(np.uint8)


def create_false_color_image(cube: np.ndarray) -> np.ndarray:
    """Compose a false color RGB image from three cube bands.

    Uses band 60 for red, band 30 for green, and band 10 for blue
    (the standard Cuprite false color combination), each normalized
    independently.

    Args:
        cube: Hyperspectral cube of shape (height, width, bands).

    Returns:
        RGB image as a uint8 NumPy array of shape (height, width, 3).

    Raises:
        ValueError: If the cube has fewer than 61 bands.
    """
    n_bands = cube.shape[2]
    if n_bands < 61:
        raise ValueError(
            "False color composite requires bands "
            f"{RED_BAND_INDEX}, {GREEN_BAND_INDEX}, and {BLUE_BAND_INDEX} "
            f"(at least 61 bands), but the cube only has {n_bands}."
        )

    red = normalize_band(cube[:, :, RED_BAND_INDEX])
    green = normalize_band(cube[:, :, GREEN_BAND_INDEX])
    blue = normalize_band(cube[:, :, BLUE_BAND_INDEX])

    return np.dstack((red, green, blue))


def plot_false_color_image(
    rgb_image: np.ndarray,
    selected_pixel: tuple[int, int] | None = None,
) -> go.Figure:
    """Build a clickable Plotly figure for a false color RGB image.

    Args:
        rgb_image: RGB image as a uint8 array of shape (height, width, 3).
        selected_pixel: Optional (x, y) pixel to highlight with a red
            circular marker. Pass None to show the image with no marker.

    Returns:
        A Plotly figure showing the image with pixel-accurate hover/click
        coordinates and no axis clutter.
    """
    fig = px.imshow(rgb_image)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_traces(hovertemplate="x: %{x}<br>y: %{y}<extra></extra>")

    if selected_pixel is not None:
        sel_x, sel_y = selected_pixel
        fig.add_trace(
            go.Scatter(
                x=[sel_x],
                y=[sel_y],
                mode="markers",
                marker=dict(
                    color="red",
                    size=16,
                    symbol="circle-open",
                    line=dict(color="red", width=3),
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    return fig


def extract_spectrum(cube: np.ndarray, x: int, y: int) -> np.ndarray:
    """Extract the spectral signature at one pixel.

    Args:
        cube: Hyperspectral cube of shape (height, width, bands).
        x: Column (width) coordinate.
        y: Row (height) coordinate.

    Returns:
        1D array of reflectance values across all bands for pixel (x, y).
    """
    return cube[y, x, :]


def plot_spectrum(spectrum: np.ndarray, x: int, y: int) -> go.Figure:
    """Build an interactive line chart of a spectral signature.

    Args:
        spectrum: 1D array of per-band values for one pixel.
        x: Column coordinate of the pixel (used only in the chart title).
        y: Row coordinate of the pixel (used only in the chart title).

    Returns:
        A Plotly figure with spectral band on the x-axis and reflectance on
        the y-axis, markers on each point, and a clean white background.
    """
    band_numbers = np.arange(len(spectrum))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=band_numbers,
            y=spectrum,
            mode="lines+markers",
            line=dict(color="#2563eb", width=3),
            marker=dict(size=5),
        )
    )
    fig.update_layout(
        title=f"Spectral Signature - Pixel ({x},{y})",
        xaxis_title="Spectral Band",
        yaxis_title="Reflectance",
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="x unified",
        autosize=True,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#eef0f2", gridwidth=1, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#eef0f2", gridwidth=1, zeroline=False)
    return fig


def normalize_spectrum_for_display(spectrum: np.ndarray) -> np.ndarray:
    """Min-max scale a spectrum to [0, 1], for plotting only.

    This is purely cosmetic so two spectra in different units (e.g. raw
    digital numbers vs. reflectance) can be compared on one chart - never
    use the result for SAM or any other quantitative computation. A
    constant spectrum (max == min) is returned as all zeros, matching
    normalize_band's convention.
    """
    spectrum = spectrum.astype(np.float64)
    spectrum_min = spectrum.min()
    spectrum_range = spectrum.max() - spectrum_min

    if spectrum_range == 0:
        return np.zeros_like(spectrum)

    return (spectrum - spectrum_min) / spectrum_range


def plot_spectral_comparison(
    pixel_spectrum: np.ndarray,
    reference_spectrum: np.ndarray,
    x: int,
    y: int,
) -> go.Figure:
    """Build a chart comparing a pixel's spectrum to a reference mineral.

    Both spectra are independently min-max normalized to [0, 1] purely for
    display, since the pixel spectrum is raw digital numbers and the
    reference spectrum is reflectance - two different units that would
    otherwise not be visually comparable on one axis. This normalization
    is display-only and has no effect on any SAM computation.

    Args:
        pixel_spectrum: 1D array of per-band values for the selected pixel.
        reference_spectrum: 1D array of per-band reference values for the
            best-matching mineral, same band count as pixel_spectrum.
        x: Column coordinate of the pixel (used only in the title).
        y: Row coordinate of the pixel (used only in the title).

    Returns:
        A Plotly figure with the pixel spectrum as a solid blue line with
        markers, and the reference spectrum as a dashed red line, sharing
        one x-axis (spectral band).
    """
    band_numbers = np.arange(len(pixel_spectrum))
    pixel_display = normalize_spectrum_for_display(pixel_spectrum)
    reference_display = normalize_spectrum_for_display(reference_spectrum)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=band_numbers,
            y=pixel_display,
            mode="lines+markers",
            name="Selected Pixel",
            line=dict(color="#2563eb", width=3),
            marker=dict(size=5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=band_numbers,
            y=reference_display,
            mode="lines",
            name="Reference Mineral",
            line=dict(color="#dc2626", width=2, dash="dash"),
        )
    )
    fig.update_layout(
        title=dict(text=f"Spectral Comparison<br><sup>Pixel ({x},{y}) vs Best Match</sup>"),
        xaxis_title="Spectral Band",
        yaxis_title="Normalized Reflectance",
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="x unified",
        autosize=True,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#eef0f2", gridwidth=1, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#eef0f2", gridwidth=1, zeroline=False)
    return fig
