"""Select datasets and filters and lay out the Bangkok Streamlit dashboard."""

from calendar import day_abbr, day_name
from datetime import date
import os
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

from src.data_analysis import (
    DEFAULT_OUTPUT, DETAIL_PREFIX, EQUAL_HOURS, EQUAL_IMAGES, RAIN_THRESHOLD_MM, YOLO_COLUMNS,
    filter_cells, rainy_hours, summarize,
)
from src.data_visualization import (
    TABS as LAKE_TABS, coverage, gold_frame, insights, overview, rate_ceiling,
    render_tabs, road_analysis, selection_color, spatial, temporal, weather_comparison,
)
from src.spatial_analysis import LOCATION_FIELDS, spatial_statistics


@st.cache_data(show_spinner=False)
def load_cells(path, modified_ns):
    data = pd.read_csv(path, dtype={col: "string" for col in
                                   ("camera_id", "date", "location_detail_en", "road_class", "osm_road_name",
                                    "reviewed_road_label")})
    data["weekday"] = pd.to_datetime(data["date"]).dt.day_of_week
    return data


def main():
    st.set_page_config(page_title="Bangkok CCTV Traffic Analysis", layout="wide")
    st.title("Bangkok CCTV Traffic Analysis")
    st.caption("Vehicle detections in sampled images · Bangkok local time (UTC+7)")
    pilot_dir = DEFAULT_OUTPUT.parents[2] / "interim/pilot"
    lake_dir = Path(os.environ.get("CCTV_LAKE_DIR", DEFAULT_OUTPUT.parents[2] / "lakehouse"))
    try:
        gold = gold_frame(lake_dir)
    except duckdb.Error:
        gold = None
        st.warning("The Gold catalog is temporarily unavailable. Check the catalog after the pipeline writer finishes.")
    datasets = {
        "Colab · YOLO26l + SigLIP labels": DEFAULT_OUTPUT.with_name("camera_hour_colab.csv.gz"),
        "Baseline · inherited detections": DEFAULT_OUTPUT,
        "Enriched baseline · inherited detections": DEFAULT_OUTPUT.with_name("camera_hour_external.csv.gz"),
        "Enriched independent full archive": DEFAULT_OUTPUT.with_name("camera_hour_independent_external.csv.gz"),
        "Independent full archive": DEFAULT_OUTPUT.with_name("camera_hour_independent.csv.gz"),
        "Independent pilot": pilot_dir / "camera_hour.csv.gz",
        "Enriched independent pilot": pilot_dir / "camera_hour_external.csv.gz",
    }
    available = {label: path for label, path in datasets.items() if path.is_file()}
    if gold is not None:
        colab = {label: path for label, path in available.items() if label.startswith("Colab")}
        available = {**colab, "Gold · independent full archive": None, **available}
    if not available:
        st.error("Build or obtain a camera-hour dataset. See README.md for the source options.")
        st.stop()
    with st.sidebar:
        dataset = st.selectbox("Dataset", list(available))
    path = available[dataset]
    if "pilot" in dataset.lower():
        st.info("Independent pilot sample. Its coverage and counts describe the selected pilot captures only.")

    if path is None:
        data = gold
        data["weekday"] = pd.to_datetime(data["date"]).dt.day_of_week
    else:
        data = load_cells(path, path.stat().st_mtime_ns)
    has_weather = "precipitation" in data
    cameras = data[LOCATION_FIELDS].drop_duplicates("camera_id")
    first, last = date.fromisoformat(data["date"].min()), date.fromisoformat(data["date"].max())
    active_hours = data.loc[data["images"].gt(0) | data["raw_images"].fillna(0).gt(0), "hour"]
    default_hours = (0, 23) if active_hours.empty else (int(active_hours.min()), int(active_hours.max()))
    names = cameras.set_index("camera_id")["camera_name"].to_dict()
    with st.sidebar:
        st.header("Filters")
        scope = st.date_input("Date range", value=(first, last), min_value=first, max_value=last)
        hour_range = st.slider("Hour of day (Bangkok)", 0, 23, default_hours)
        weekdays = st.multiselect("Days of week", sorted(data["weekday"].unique()),
                                  format_func=lambda day: day_name[day], placeholder="All days")
        weather = "All weather"
        if has_weather:
            weather = st.selectbox("Weather", ["All weather", "Rainy", "Dry"],
                                   help=f"Rainy is at least {RAIN_THRESHOLD_MM:g} mm of hourly ERA5 precipitation. "
                                        "Dry is below that threshold. Only All weather includes missing readings.")
        roads_selected = st.multiselect("Roads", sorted(cameras["road"].unique()), placeholder="All roads")
        options = cameras[cameras["road"].isin(roads_selected)] if roads_selected else cameras
        cameras_selected = st.multiselect("Cameras", sorted(options["camera_id"]), placeholder="All matching cameras",
                                          format_func=lambda cam: f"{cam} · {names[cam]}")
        view = st.radio("Vehicle labels", ["YOLO classes", "Detailed where available"])
        available = YOLO_COLUMNS if view == "YOLO classes" else [col for col in data if col.startswith(DETAIL_PREFIX)]
        types = st.multiselect("Vehicle types", available, format_func=lambda label: label.split(":", 1)[1],
                               placeholder="All vehicle types") or available
        weighting = st.radio("Average weighting", [EQUAL_HOURS, EQUAL_IMAGES],
                             help="Choose whether each observed camera-hour or each analyzed image has equal weight.")

    if not scope or len(scope) != 2:
        st.info("Choose a start and an end date.")
        return
    scope_cells = filter_cells(data, scope, hour_range, weekdays, roads_selected, cameras_selected)
    if scope_cells.empty:
        st.info("No dates and cameras match these filters. Adjust the date, day of week, or location selection.")
        return

    cells = scope_cells
    if weather != "All weather":
        cells = scope_cells.loc[rainy_hours(scope_cells["precipitation"]).eq(weather == "Rainy")]
    days = ", ".join(day_abbr[index] for index in sorted(weekdays))
    day_scope = f" · {days}" if weekdays else ""
    weather_scope = f" · {weather}" if has_weather else ""
    start, end = scope
    st.caption(f"{start:%d %b %Y} – {end:%d %b %Y} · {hour_range[0]:02d}:00–{hour_range[1]:02d}:59"
               f"{day_scope}{weather_scope} · {weighting}")
    if cells.empty:
        st.warning("No camera-hours match this weather selection.")
    elif not cells["images"].gt(0).any():
        st.warning("No analyzed images match these filters. Coverage shows the available sampling information.")
    if view != "YOLO classes":
        st.caption(f"{cells['accepted_labels'].sum():,} of {cells['vehicles'].sum():,} detections have accepted detailed "
                   "labels in this scope. The remaining detections use their YOLO classes.")

    tab_names = ["Overview", "Spatial Analysis", "Temporal Analysis", "Road and Vehicle Analysis", "Coverage", "Insights"]
    if gold is not None:
        tab_names.extend(LAKE_TABS)
    summary_tab, spatial_tab, time_tab, road_tab, coverage_tab, insights_tab, *lake_tabs = st.tabs(tab_names)
    if lake_tabs:
        render_tabs(lake_dir, lake_tabs)
    with insights_tab:
        if has_weather:
            weather_comparison(scope_cells, types)
        insights(cells, types)
    if cells.empty:
        return

    color = selection_color(types)
    camera_rates = summarize(cells, ["camera_id"], types, weighting)
    road_rates = summarize(cells, ["road"], types, weighting)
    camera_stats, roads = spatial_statistics(camera_rates, road_rates, cameras)
    map_scale = rate_ceiling(data["vehicles"].div(data["images"].where(data["images"].gt(0))))

    with summary_tab:
        overview(cells, types, weighting)
    with spatial_tab:
        spatial(camera_stats, roads, color, map_scale)
    with time_tab:
        temporal(cells, roads, types, weighting, color)
    with road_tab:
        road_analysis(cells, roads, types, weighting)
    with coverage_tab:
        coverage(cells)


if __name__ == "__main__":
    main()
