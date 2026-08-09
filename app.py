"""HyperMiner AI - Streamlit application entry point."""

import pandas as pd
import streamlit as st
from streamlit_plotly_events import plotly_events

from utils.data_loader import get_dataset_info, load_hyperspectral_cube
from utils.llm import OllamaUnavailableError, generate_geology_report
from utils.sam import get_best_match, get_top_matches, load_reference_library
from utils.visualization import (
    create_false_color_image,
    extract_spectrum,
    plot_false_color_image,
    plot_spectral_comparison,
)

REFERENCE_LIBRARY_PATH = "data/Cuprite_GT_nEnd12.mat"

st.set_page_config(
    page_title="HyperMiner AI",
    page_icon="⛏️",
    layout="wide",
)


def render_sidebar() -> str:
    """Render the sidebar navigation and return the selected page."""
    st.sidebar.title("Navigation")
    return st.sidebar.radio("Go to", ["Home", "Analysis", "About"])


def render_home() -> None:
    st.title("HyperMiner AI")
    st.subheader("AI-powered Hyperspectral Mineral Identification")

    st.write(
        "HyperMiner AI is a hyperspectral analysis tool for identifying "
        "mineral composition from spectral imaging data."
    )

    uploaded_file = st.file_uploader("Upload hyperspectral dataset", type=["mat"])

    if uploaded_file is None:
        st.info("Upload a hyperspectral dataset to begin analysis.")
        return

    try:
        cube = load_hyperspectral_cube(uploaded_file)
    except (KeyError, ValueError) as exc:
        st.error(f"Could not load dataset: {exc}")
        return

    info = get_dataset_info(cube)

    st.divider()
    st.subheader("Dataset Information")
    st.divider()

    columns = st.columns(5)
    columns[0].metric("Height", info["height"])
    columns[1].metric("Width", info["width"])
    columns[2].metric("Bands", info["bands"])
    columns[3].metric("Data Type", info["dtype"])
    columns[4].metric("Shape", str(info["shape"]))

    st.success("Dataset loaded successfully.")

    render_visualization(cube, info, uploaded_file.name)


def render_visualization(cube, info: dict, dataset_name: str) -> None:
    """Render the false color image, pixel click handling, and spectrum."""
    st.divider()
    st.subheader("False Color Visualization")

    rgb_image = create_false_color_image(cube)
    selected_pixel = st.session_state.get("selected_pixel")

    # Centered, larger display column for the image.
    _, center_col, _ = st.columns([1, 2, 1])
    with center_col:
        fig = plot_false_color_image(rgb_image, selected_pixel)

        # Streamlit's native st.plotly_chart(on_select=...) relies on
        # Plotly's `plotly_selected` event, which Plotly.js never fires for
        # image traces (px.imshow) — see
        # https://github.com/streamlit/streamlit/issues/8760.
        # streamlit-plotly-events listens for the lower-level `plotly_click`
        # event instead, which image traces do fire.
        clicked_points = plotly_events(
            fig,
            click_event=True,
            override_height=750,
            key="false_color_chart",
        )
        st.caption("False Color Composite  \n(Bands 60, 30, 10)")

    if clicked_points:
        new_pixel = (
            int(round(clicked_points[0]["x"])),
            int(round(clicked_points[0]["y"])),
        )
        if new_pixel != selected_pixel:
            # Rerun once so the marker overlay (drawn from session_state,
            # above) reflects this click immediately instead of lagging
            # one click behind. Guarded by the equality check so it only
            # fires on an actual new selection, never in a loop.
            st.session_state["selected_pixel"] = new_pixel
            st.rerun()

    selected_pixel = st.session_state.get("selected_pixel")
    if selected_pixel is None:
        return

    # Clamp against the current cube in case a smaller dataset was
    # uploaded after a pixel was selected on a larger one.
    sel_x = min(max(selected_pixel[0], 0), info["width"] - 1)
    sel_y = min(max(selected_pixel[1], 0), info["height"] - 1)

    st.subheader("Selected Pixel")
    st.caption("Pixel Coordinates")
    col_x, col_y = st.columns(2)
    col_x.metric("X", sel_x)
    col_y.metric("Y", sel_y)

    spectrum = extract_spectrum(cube, sel_x, sel_y)
    render_mineral_identification(spectrum, sel_x, sel_y, dataset_name)


def render_mineral_identification(spectrum, x: int, y: int, dataset_name: str) -> None:
    """Run SAM for the current pixel and display the comparison chart,
    ranked results table, best-match metrics, and a plain-language
    explanation of how the match was determined."""
    reference_library, mineral_names, _ = load_reference_library(REFERENCE_LIBRARY_PATH)

    best_name, best_angle, best_similarity, best_reference_spectrum = get_best_match(
        spectrum, reference_library, mineral_names
    )

    st.plotly_chart(
        plot_spectral_comparison(spectrum, best_reference_spectrum, x, y),
        use_container_width=True,
    )

    st.divider()
    st.subheader("Mineral Identification")

    top_matches = get_top_matches(spectrum, reference_library, mineral_names, top_n=5)

    table_rows = [
        {"Rank": rank, "Mineral": name, "Similarity (%)": round(similarity, 1)}
        for rank, (name, similarity) in enumerate(top_matches, start=1)
    ]

    def highlight_best_match(row):
        style = "background-color: #fde68a; font-weight: bold" if row["Rank"] == 1 else ""
        return [style] * len(row)

    st.dataframe(
        pd.DataFrame(table_rows).style.apply(highlight_best_match, axis=1),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.subheader("Spectral Matching Results")
    col_mineral, col_angle, col_similarity = st.columns(3)
    col_mineral.metric("Best Mineral", best_name)
    col_angle.metric("SAM Angle", f"{best_angle:.3f} radians")
    col_similarity.metric("Similarity", f"{best_similarity:.1f} %")

    with st.expander("How was this mineral identified?"):
        st.markdown(
            "The selected pixel's spectrum was compared against all 12 "
            "reference mineral spectra using the Spectral Angle Mapper "
            "(SAM) algorithm. Rather than comparing brightness, SAM "
            "measures the angle between two spectra treated as vectors, "
            "so it focuses on the *shape* of each spectral curve rather "
            "than its magnitude. The mineral whose reference spectrum has "
            "the smallest angle to the pixel's spectrum is selected as "
            "the best match - that angle, in radians, is the SAM Angle "
            "shown above. The Similarity (%) score is a more intuitive "
            "rescaling of that same angle, where 100% means a perfect "
            "match and 0% means the spectra are maximally dissimilar."
        )

    render_ai_interpretation(dataset_name, x, y, best_name, best_angle, best_similarity, top_matches)


def render_ai_interpretation(
    dataset_name: str,
    x: int,
    y: int,
    best_name: str,
    best_angle: float,
    best_similarity: float,
    top_matches: list,
) -> None:
    """Let the user optionally generate an LLM geological interpretation
    of the already-computed SAM result for the current pixel.

    The LLM is never called automatically and never recomputes SAM - it
    only receives the SAM results that were already computed above.
    """
    st.divider()
    st.subheader("AI Geological Interpretation")

    # Keyed per-pixel so switching pixels doesn't show a stale
    # interpretation for a different mineral, and revisiting a pixel
    # doesn't require calling the LLM again.
    state_key = f"ai_report_{x}_{y}"

    if st.button("Generate Interpretation"):
        report_data = {
            "dataset": dataset_name,
            "pixel": {"x": x, "y": y},
            "best_match": {
                "mineral": best_name,
                "similarity": best_similarity,
                "sam_angle": best_angle,
            },
            "top_matches": [
                {"mineral": name, "similarity": similarity}
                for name, similarity in top_matches
            ],
            "sensor": "AVIRIS",
        }
        with st.spinner("Generating geological interpretation..."):
            try:
                interpretation = generate_geology_report(report_data)
                st.session_state[state_key] = {"ok": True, "text": interpretation}
            except OllamaUnavailableError as exc:
                st.session_state[state_key] = {"ok": False, "text": str(exc)}

    result = st.session_state.get(state_key)
    if result is None:
        return

    if result["ok"]:
        with st.container(border=True):
            st.markdown(result["text"])
    else:
        st.error(result["text"])


def render_analysis() -> None:
    st.title("Analysis")
    st.write("Analysis tools will be available here.")


def render_about() -> None:
    st.title("About")
    st.write("HyperMiner AI is a hyperspectral mineral analysis project.")


def main() -> None:
    page = render_sidebar()

    if page == "Home":
        render_home()
    elif page == "Analysis":
        render_analysis()
    elif page == "About":
        render_about()


if __name__ == "__main__":
    main()
