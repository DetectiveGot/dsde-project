"""Interactive analysis of vehicle detections in Bangkok CCTV snapshots."""

from datetime import date
from math import cos, log2, radians
from pathlib import Path

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from src.traffic_analysis import (
    DEFAULT_OUTPUT,
    DETAIL_PREFIX,
    EQUAL_HOURS,
    EQUAL_IMAGES,
    UNKNOWN_ROAD,
    YOLO_COLUMNS,
    matched_camera_hours,
    summarize,
    type_mix,
)


BLUE = "#167A9D"
RATE = "Vehicles per image"
RATE_TOOLTIP = alt.Tooltip("vehicles_per_image:Q", title=RATE, format=".2f")
IMAGES_TOOLTIP = alt.Tooltip("images:Q", title="Processed images", format=",d")
HOURS_TOOLTIP = alt.Tooltip("observed_camera_hours:Q", title="Observed camera-hours", format=",d")
TABLE_FORMATS = {
    "vehicles_per_image": st.column_config.NumberColumn(RATE, format="%.2f"),
    "detection_share": st.column_config.NumberColumn("Share of all detections", format="percent"),
    "share": st.column_config.NumberColumn("Share of all detections", format="percent"),
    "images": "Processed images",
    "detections": "Selected detections",
    "vehicles": "All detections",
    "all_detections": "All detections",
    "zero_vehicle_images": "Zero-vehicle images",
    "observed_camera_hours": "Observed camera-hours",
    "camera_hours": "Selected camera-hours",
    "camera_id": "Camera ID",
    "camera_name": "Camera location",
    "location_detail_en": "View direction",
    "road": "Road",
    "road_source": "Road assignment source",
    "vehicle_type": "Vehicle type",
    "hour": "Hour (Bangkok)",
    "date": "Date",
    "raw_images": "Archived images",
    "rejected_images": "Known rejects",
    "other_unprocessed": "Other archived images without results",
}


@st.cache_data(show_spinner=False)
def load_cells(path, modified_ns):
    return pd.read_csv(path, dtype={"camera_id": "string", "date": "string", "location_detail_en": "string"})


def show_map(camera_stats):
    mappable = camera_stats.dropna(subset=["latitude", "longitude"]).copy()
    if mappable.empty:
        st.info("No coordinates are available for the selected cameras.")
        return

    rate = mappable["vehicles_per_image"]
    mappable["marker_size"] = 3 + 1.1 * rate.fillna(0).clip(upper=40).pow(0.5)
    mappable["marker_color"] = [[22, 122, 157, 215] if observed else [111, 124, 139, 130]
                                for observed in mappable["images"].gt(0)]
    mappable["mean_label"] = rate.map(lambda value: f"{value:.2f}" if pd.notna(value) else "Unavailable")
    mappable["image_label"] = mappable["images"].map("{:,}".format)
    fields = ["camera_id", "camera_name", "road", "latitude", "longitude", "marker_size", "marker_color",
              "mean_label", "image_label"]
    south, north = mappable["latitude"].min(), mappable["latitude"].max()
    west, east = mappable["longitude"].min(), mappable["longitude"].max()
    latitude, longitude = (south + north) / 2, (west + east) / 2
    span = max(east - west, (north - south) / cos(radians(latitude)), 0.015625)
    # A quarter-degree span fits the city overview at zoom 10. Zoom in for tighter selections.
    view = pdk.ViewState(latitude=latitude, longitude=longitude,
                         zoom=min(14, max(10, 10 + log2(0.25 / span))), min_zoom=10, max_zoom=18)
    layer = pdk.Layer(
        "ScatterplotLayer", mappable[fields], get_position="[longitude, latitude]", get_radius="marker_size",
        # PyDeck treats unquoted string arguments as data accessors.
        radius_units="'pixels'", radius_max_pixels=10, get_fill_color="marker_color", pickable=True,
        auto_highlight=True,
    )
    deck = pdk.Deck(
        layers=[layer], initial_view_state=view, map_style=pdk.map_styles.LIGHT,
        views=[pdk.View(type="MapView", controller={"scrollZoom": False})],
        tooltip={"text": "Camera {camera_id} · {camera_name}\n{road}\n"
                         "Vehicles per image: {mean_label}\nProcessed images: {image_label}"},
    )
    st.pydeck_chart(deck, height=460)
    unmapped = len(camera_stats) - len(mappable)
    text = "Larger markers indicate more vehicles per image. Gray markers have no processed images in this selection."
    if unmapped:
        text += f" {unmapped} cameras lack map coordinates and appear in the table below."
    st.caption(text)


def overview(cells, cameras, types, weighting):
    camera_stats = summarize(cells, ["camera_id"], types, weighting).merge(cameras, on="camera_id")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Camera map")
        show_map(camera_stats)
    with right:
        st.subheader("Vehicle mix")
        mix = type_mix(cells.assign(selection="All"), ["selection"], types, weighting)
        if mix["share"].notna().any():
            chart = alt.Chart(mix).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
                x=alt.X("share:Q", title="Share of all detections", axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("vehicle_type:N", title=None, sort="-x"),
                tooltip=[alt.Tooltip("vehicle_type:N", title="Vehicle type"),
                         alt.Tooltip("share:Q", title="Share of all detections", format=".1%"),
                         alt.Tooltip("detections:Q", title="Detections", format=",d"), RATE_TOOLTIP],
            ).properties(height=max(180, 25 * len(mix)))
            st.altair_chart(chart, width="stretch")
        else:
            st.info("Vehicle shares are unavailable because this selection has zero detections.")
        st.caption("Each share uses all detections in the selected cameras, dates, and hours.")

    st.subheader("Road averages")
    road_stats = summarize(cells, ["road"], types, weighting)
    ordered = road_stats[road_stats["road"].ne(UNKNOWN_ROAD)].dropna(subset=["vehicles_per_image"])
    shown = ordered.nlargest(12, "vehicles_per_image")
    if shown.empty:
        st.info("No processed images are available for roads with a name in the selected camera metadata.")
    else:
        chart = alt.Chart(shown).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
            x=alt.X("vehicles_per_image:Q", title=RATE), y=alt.Y("road:N", title=None, sort="-x"),
            tooltip=[alt.Tooltip("road:N", title="Road"), RATE_TOOLTIP, IMAGES_TOOLTIP, HOURS_TOOLTIP],
        ).properties(height=max(130, 24 * len(shown)))
        st.altair_chart(chart, width="stretch")
        if len(ordered) > len(shown):
            st.caption(f"Showing the 12 highest averages among {len(ordered)} named roads with observations.")

    with st.expander("Camera statistics"):
        columns = ["camera_id", "camera_name", "road", "road_source", "location_detail_en", "latitude", "longitude",
                   "images", "zero_vehicle_images", "vehicles_per_image", "detections", "detection_share"]
        st.dataframe(camera_stats[columns], column_config=TABLE_FORMATS, hide_index=True, width="stretch")


def temporal(cells, types, weighting):
    st.subheader("Vehicles per image by date and hour")
    hourly = summarize(cells, ["date", "hour"], types, weighting)
    tooltip = [alt.Tooltip("date:N", title="Date"), alt.Tooltip("hour:O", title="Hour (Bangkok)"),
               RATE_TOOLTIP, IMAGES_TOOLTIP, HOURS_TOOLTIP]
    grid = alt.Chart(hourly).encode(x=alt.X("hour:O", title="Hour (Bangkok)"), y=alt.Y("date:N", title=None))
    background = grid.mark_rect(color="#D9E2E8", stroke="white").encode(tooltip=tooltip)
    observed = grid.transform_filter("isValid(datum.vehicles_per_image)").mark_rect(stroke="white").encode(
        color=alt.Color("vehicles_per_image:Q", title=RATE, scale=alt.Scale(scheme="blues")), tooltip=tooltip,
    )
    st.altair_chart((background + observed).properties(height=max(150, 30 * hourly["date"].nunique())), width="stretch")
    st.caption("Gray cells have no processed images. An observed zero has a numeric value of 0.")

    st.subheader("Compare days")
    all_dates = sorted(cells["date"].unique())
    if len(all_dates) < 2:
        st.info("Select a date range with at least two days to compare.")
        return
    dates = st.multiselect("Days to compare", all_dates, default=all_dates, key="compare_dates")
    matched = st.checkbox("Use the same cameras and hours on every compared day", value=True)
    if len(dates) < 2:
        st.info("Choose at least two comparison dates.")
        return
    selected = cells[cells["date"].isin(dates)]
    comparable = matched_camera_hours(selected, dates) if matched else selected
    if not comparable["images"].gt(0).any():
        st.info("This comparison has no processed images. Widen the filters or clear the matching option.")
        return

    by_date = summarize(comparable, ["date"], types, weighting)
    if matched:
        pairs = int(by_date["observed_camera_hours"].iloc[0])
        st.caption(f"Each day uses the same {pairs:,} camera and clock-hour pairs. "
                   "The table shows the number of images available for each day.")
    else:
        st.caption("Each day uses its available camera-hours. Camera and hour coverage can differ across days.")
    by_hour = summarize(comparable, ["date", "hour"], types, weighting)
    chart = alt.Chart(by_hour.dropna(subset=["vehicles_per_image"])).mark_point(filled=True, size=65).encode(
        x=alt.X("hour:O", title="Hour (Bangkok)", sort=sorted(cells["hour"].unique().tolist())),
        y=alt.Y("vehicles_per_image:Q", title=RATE), color=alt.Color("date:N", title="Date"), tooltip=tooltip,
    ).properties(height=290)
    st.altair_chart(chart, width="stretch")
    st.dataframe(by_date, column_config=TABLE_FORMATS, hide_index=True, width="stretch")


def breakdown(cells, types, weighting):
    levels = {
        "Road": ["road"], "Camera": ["camera_id", "camera_name", "road"],
        "Date": ["date"], "Hour": ["hour"], "Date and hour": ["date", "hour"],
        "Road, date and hour": ["road", "date", "hour"],
        "Camera, date and hour": ["camera_id", "camera_name", "road", "date", "hour"],
    }
    level = st.selectbox("Group vehicle types by", list(levels))
    mix = type_mix(cells, levels[level], types, weighting)
    st.caption("Blank averages indicate missing processed images. Shares require at least one detection of any type.")
    st.dataframe(mix, column_config=TABLE_FORMATS, hide_index=True, width="stretch")
    st.download_button("Download breakdown CSV", mix.to_csv(index=False).encode("utf-8-sig"),
                       file_name="bangkok_vehicle_type_breakdown.csv", mime="text/csv")


def coverage(cells):
    counts = cells.assign(observed_camera_hours=cells["images"].gt(0).astype(int), camera_hours=1)
    columns = ["images", "zero_vehicle_images", "observed_camera_hours", "camera_hours", "rejected_images"]
    has_archive = cells["raw_images"].notna().any()
    if has_archive:
        counts["other_unprocessed"] = counts["raw_images"] - counts["images"] - counts["rejected_images"]
        columns += ["raw_images", "other_unprocessed"]
    daily = counts.groupby("date", observed=True)[columns].sum().reset_index()
    chart = alt.Chart(daily).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
        x=alt.X("date:N", title=None), y=alt.Y("images:Q", title="Processed images"),
        tooltip=[alt.Tooltip("date:N", title="Date"), IMAGES_TOOLTIP, HOURS_TOOLTIP],
    ).properties(height=220)
    st.altair_chart(chart, width="stretch")
    st.dataframe(daily, column_config=TABLE_FORMATS, hide_index=True, width="stretch")
    st.caption("Known rejects come from the rejection log. Selected camera-hours count every camera, date, and hour "
               "in the filters. A camera-hour can have no processed images for several reasons.")
    if has_archive:
        st.caption("The archive can show which recorded images lack detection results. A capture that never reached "
                   "the archive cannot be counted without a capture schedule.")
    else:
        st.info("Archive coverage is unavailable. Rebuild with the raw image directory to include archived counts.")


def main():
    st.set_page_config(page_title="Bangkok Vehicle Traffic Pattern Analysis", layout="wide")
    st.title("Bangkok Vehicle Traffic Pattern Analysis")
    st.caption("Vehicles visible in sampled CCTV images · Bangkok local time (UTC+7)")
    if not DEFAULT_OUTPUT.is_file():
        st.error("Build the dataset first with `python src/traffic_analysis.py`. See README.md for archive coverage.")
        st.stop()
    data = load_cells(Path(DEFAULT_OUTPUT), DEFAULT_OUTPUT.stat().st_mtime_ns)
    cameras = data[["camera_id", "camera_name", "road", "road_source", "latitude", "longitude", "location_detail_en"]]
    cameras = cameras.drop_duplicates("camera_id")
    first, last = date.fromisoformat(data["date"].min()), date.fromisoformat(data["date"].max())
    active_hours = data.loc[data["images"].gt(0) | data["raw_images"].fillna(0).gt(0), "hour"]
    labels = cameras.set_index("camera_id")["camera_name"].to_dict()

    with st.sidebar:
        st.header("Filters")
        road_filter = st.multiselect("Roads", sorted(cameras["road"].unique()), placeholder="All roads")
        options = cameras[cameras["road"].isin(road_filter)] if road_filter else cameras
        camera_filter = st.multiselect("Cameras", sorted(options["camera_id"]), placeholder="All matching cameras",
                                       format_func=lambda cam: f"{cam} · {labels[cam]}")
        scope = st.date_input("Date range", value=(first, last), min_value=first, max_value=last)
        start_hour, end_hour = st.slider("Hour of day (Bangkok)", 0, 23, (int(active_hours.min()), int(active_hours.max())))
        view = st.radio("Vehicle labels", ["YOLO classes", "Detailed where available"])
        options_by_type = YOLO_COLUMNS if view == "YOLO classes" else [c for c in data if c.startswith(DETAIL_PREFIX)]
        types = st.multiselect("Vehicle types", options_by_type, format_func=lambda col: col.split(":", 1)[1],
                               placeholder="All vehicle types") or options_by_type
        weighting = st.radio("Average weighting", [EQUAL_HOURS, EQUAL_IMAGES],
                             help="Equal camera-hour weight gives each observed camera, date, and hour equal weight. "
                                  "Equal image weight gives each processed image equal weight.")
    if len(scope) != 2:
        st.info("Choose a start and an end date.")
        st.stop()

    camera_ids = camera_filter or options["camera_id"]
    cells = data[data["camera_id"].isin(camera_ids) & data["date"].between(*(day.isoformat() for day in scope))
                 & data["hour"].between(start_hour, end_hour)]
    totals = summarize(cells, [], types, weighting).iloc[0]
    st.markdown("Snapshot counts measure how many detected vehicles were visible at capture time. "
                "They cannot establish traffic flow, speed, or unique trips.")
    figures = st.columns(4)
    rate = totals["vehicles_per_image"]
    figures[0].metric(RATE, f"{rate:.2f}" if pd.notna(rate) else "—")
    figures[1].metric("Processed images", f"{int(totals['images']):,}")
    figures[2].metric("Zero-vehicle images", f"{int(totals['zero_vehicle_images']):,}")
    figures[3].metric("Cameras with results", f"{cells.loc[cells['images'].gt(0), 'camera_id'].nunique():,}")
    weight_caption = ("Each observed camera-date-hour is weighted equally." if weighting == EQUAL_HOURS
                      else "Each processed image is weighted equally.")
    st.caption(f"{weight_caption} Vehicle filters keep every processed image in the denominator.")
    if view == "Detailed where available":
        st.caption(f"Saved detailed results cover {cells['classifier_rows'].sum():,} of {cells['vehicles'].sum():,} "
                   f"detections in this scope. {cells['accepted_labels'].sum():,} have accepted detailed labels. "
                   "The remaining detections use their YOLO classes.")
    if not totals["images"]:
        st.warning("No processed images match these filters. Review capture availability in Coverage.")

    location_tab, time_tab, detail_tab, coverage_tab = st.tabs(["Map and roads", "Time and days", "Breakdown", "Coverage"])
    with location_tab:
        overview(cells, cameras[cameras["camera_id"].isin(camera_ids)], types, weighting)
    with time_tab:
        temporal(cells, types, weighting)
    with detail_tab:
        breakdown(cells, types, weighting)
    with coverage_tab:
        coverage(cells)


if __name__ == "__main__":
    main()
