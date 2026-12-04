"""Interactive analysis of vehicle detections in Bangkok CCTV snapshots."""

from calendar import day_abbr, day_name
from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

from src.traffic_analysis import (
    DEFAULT_OUTPUT, DETAIL_PREFIX, EQUAL_HOURS, EQUAL_IMAGES, UNKNOWN_ROAD, YOLO_COLUMNS,
    matched_camera_hours, summarize, type_mix,
)
from src.traffic_visualization import (
    HOUR, HOURS_TOOLTIP, IMAGES_TOOLTIP, OUTSIDE_SELECTION, RATE, SEQUENTIAL,
    camera_map, chart_style, composition_chart, filter_cells, format_metric, hour_heatmap,
    rate_bars, rate_ceiling, road_box_plot, road_composition, selection_color, time_line, vehicle_bars,
)


TABLE_FORMATS = {
    "vehicles_per_image": st.column_config.NumberColumn(RATE, format="%.2f"),
    "detection_share": st.column_config.NumberColumn("Share of all detections", format="percent"),
    "share": st.column_config.NumberColumn("Share of all detections", format="percent"),
    "images": "Images analyzed", "detections": "Selected detections", "vehicles": "All detections",
    "all_detections": "All detections", "zero_vehicle_images": "Images with zero detections",
    "observed_camera_hours": "Observed camera-hours", "camera_hours": "Selected camera-hours",
    "camera_id": "Camera ID", "camera_name": "Camera location", "location_detail_en": "View direction",
    "road": "Road", "road_source": "Road assignment source", "vehicle_type": "Vehicle type",
    "hour": HOUR, "date": "Date", "raw_images": "Archived images", "rejected_images": "Known rejects",
    "other_unprocessed": "Other archived images without results",
}
LOCATION_FIELDS = ["camera_id", "camera_name", "road", "road_source", "latitude", "longitude", "location_detail_en"]


@st.cache_data(show_spinner=False)
def load_cells(path, modified_ns):
    data = pd.read_csv(path, dtype={"camera_id": "string", "date": "string", "location_detail_en": "string"})
    data["weekday"] = pd.to_datetime(data["date"]).dt.day_of_week
    return data


def render(chart):
    st.altair_chart(chart, width="stretch", theme=None)


def table(rows):
    st.dataframe(rows, column_config=TABLE_FORMATS, hide_index=True, width="stretch")


def overview(cells, types, weighting):
    totals = summarize(cells, [], types, weighting).iloc[0]
    counts = st.columns(4)
    counts[0].metric("Vehicle detections", format_metric(totals["detections"] if totals["images"] else None))
    counts[1].metric("Cameras with observations", format_metric(cells.loc[cells["images"].gt(0), "camera_id"].nunique()))
    counts[2].metric("Images analyzed", format_metric(totals["images"]))
    counts[3].metric(RATE, format_metric(totals["vehicles_per_image"], ".2f"))

    st.subheader("Overall vehicle composition")
    mix = type_mix(cells.assign(scope="All"), ["scope"], types, weighting)
    if mix["share"].notna().any():
        render(vehicle_bars(mix))
        st.caption("Shares use all detections in the selected cameras, dates, and hours. Detailed labels share their family color.")
    else:
        st.info("Vehicle composition requires at least one detection in the selected scope.")

    with st.expander("How to read the metrics"):
        st.markdown(
            "Each detection represents a vehicle visible in a sampled CCTV image. A vehicle can appear in several "
            "images. Snapshot detections cannot establish traffic flow, speed, or individual journeys. Camera angle "
            "and field of view, lighting, sampling frequency, and detection accuracy can affect comparisons."
        )
        st.markdown(
            "Equal camera-hour weighting gives each observed camera, date, and hour equal weight. Equal image "
            "weighting gives each analyzed image equal weight. Both include images with no detections and leave "
            "periods without analyzed images missing. The vehicle filter changes the detection numerator."
        )


def spatial(cameras, roads, color, map_scale):
    st.subheader("Average detections at CCTV locations")
    points = cameras.dropna(subset=["latitude", "longitude"])
    if points.empty:
        st.info("No coordinates are available for the selected cameras.")
    else:
        st.pydeck_chart(camera_map(points, map_scale, color), height=455)
        st.caption("Circle area is proportional to detections per image on a fixed scale. "
                   "Hollow circle = observed zero. Gray dot = no analyzed images.")
    if len(points) < len(cameras):
        st.caption(f"{len(cameras) - len(points):,} cameras without coordinates are listed in the camera table.")

    points_ranked = cameras.dropna(subset=["vehicles_per_image"]).nlargest(12, "vehicles_per_image")
    points_ranked = points_ranked.assign(camera=points_ranked["camera_id"] + " · " + points_ranked["camera_name"])
    roads_ranked = roads.head(12)
    ceiling = rate_ceiling(points_ranked["vehicles_per_image"], roads_ranked["vehicles_per_image"])
    road_column, camera_column = st.columns(2, gap="large")
    with road_column:
        st.subheader("Roads by detections per image")
        if roads_ranked.empty:
            st.info("No named roads have analyzed images in this selection.")
        else:
            render(rate_bars(roads_ranked, "road", "Road", ceiling, color))
    with camera_column:
        st.subheader("Cameras by detections per image")
        if points_ranked.empty:
            st.info("No cameras have analyzed images in this selection.")
        else:
            render(rate_bars(points_ranked, "camera", "Camera", ceiling, color))
    st.caption("Rankings show up to 12 entries per chart. Hover for detections, image counts, and camera-hour coverage.")
    with st.expander("Camera statistics"):
        columns = [*LOCATION_FIELDS, "images", "zero_vehicle_images", "vehicles_per_image", "detections", "detection_share"]
        table(cameras.sort_values("vehicles_per_image", ascending=False)[columns])


def temporal(cells, roads, types, weighting, color):
    by_hour = summarize(cells, ["hour"], types, weighting)
    by_date = summarize(cells, ["date"], types, weighting)
    by_date_hour = summarize(cells, ["date", "hour"], types, weighting)
    top_roads = roads["road"].head(12).tolist()
    by_road_hour = summarize(cells[cells["road"].isin(top_roads)], ["road", "hour"], types, weighting)
    ceiling = rate_ceiling(by_hour["vehicles_per_image"], by_date["vehicles_per_image"])

    hourly, daily = st.columns(2, gap="large")
    with hourly:
        st.subheader("Hourly pattern")
        if by_hour["images"].gt(0).any():
            render(time_line(by_hour, "hour", ceiling, color))
            peak = by_hour.nlargest(1, "vehicles_per_image").iloc[0]
            if peak["vehicles_per_image"] > 0:
                st.caption(f"Highest observed hour · {int(peak['hour']):02d}:00 · "
                           f"{format_metric(peak['vehicles_per_image'], '.2f')} detections per image · "
                           f"{format_metric(peak['images'])} images")
        else:
            st.info("No analyzed images in the selected hours.")
    with daily:
        st.subheader("Daily pattern")
        if by_date["images"].gt(0).any():
            render(time_line(by_date, "date", ceiling, color))
            peak = by_date.nlargest(1, "vehicles_per_image").iloc[0]
            if by_date["images"].gt(0).sum() > 1 and peak["vehicles_per_image"] > 0:
                st.caption(f"Highest observed date · {date.fromisoformat(peak['date']):%d %b} · "
                           f"{format_metric(peak['vehicles_per_image'], '.2f')} detections per image · "
                           f"{format_metric(peak['images'])} images")
        else:
            st.info("No analyzed images in the selected dates.")
    st.caption("Hourly and daily lines share a vertical scale. Gaps indicate dates or hours without a plotted observation.")

    st.subheader("Time patterns by date and road")
    heat_max = rate_ceiling(by_date_hour["vehicles_per_image"], by_road_hour["vehicles_per_image"])
    st.markdown("**Date × hour**")
    render(hour_heatmap(by_date_hour, "date", "Date", heat_max))
    st.markdown("**Road × hour**")
    if by_road_hour.empty:
        st.info("No named roads have analyzed images in this selection.")
    else:
        render(hour_heatmap(by_road_hour, "road", "Road", heat_max, top_roads))
    st.caption("Both heatmaps share a color scale. Gray means no analyzed images. The lightest blue represents an observed zero.")

    all_dates = sorted(cells["date"].unique())
    if len(all_dates) < 14:
        st.caption("The selected period contains fewer than two weeks of dates, so weekly patterns cannot be compared.")
    if len(all_dates) > 1:
        compare_days(cells, types, weighting, color, all_dates)


def compare_days(cells, types, weighting, color, all_dates):
    with st.expander("Compare daily hourly profiles"):
        dates = st.multiselect("Days to compare", all_dates, default=all_dates[-7:], max_selections=7)
        matched = st.checkbox("Use the same cameras and hours on every compared day", value=True)
        if len(dates) < 2:
            st.info("Choose at least two dates to compare.")
            return
        comparable = matched_camera_hours(cells, dates) if matched else cells[cells["date"].isin(dates)]
        if not comparable["images"].gt(0).any():
            st.info("There are no analyzed images for this comparison. Widen the filters or use each day's available cameras.")
            return

        by_day = summarize(comparable, ["date"], types, weighting)
        if matched:
            pairs = by_day["observed_camera_hours"].iloc[0]
            st.caption(f"Each day uses the same {format_metric(pairs)} camera and clock-hour pairs.")
        else:
            st.caption("Camera and hour coverage can differ across days.")
        stats = summarize(comparable, ["date", "hour"], types, weighting)
        hours = cells[["hour"]].drop_duplicates()
        ceiling = rate_ceiling(stats["vehicles_per_image"])
        panels = st.columns(min(3, len(dates)))
        for index, day in enumerate(sorted(dates)):
            with panels[index % len(panels)]:
                st.markdown(f"**{date.fromisoformat(day).strftime('%a %d %b')}**")
                render(time_line(hours.merge(stats[stats["date"].eq(day)], on="hour", how="left"),
                                 "hour", ceiling, color, height=140))
        table(by_day)


def road_analysis(cells, roads, types, weighting):
    st.subheader("Vehicle composition by road")
    known = cells[cells["road"].ne(UNKNOWN_ROAD)]
    all_road_mix = type_mix(known, ["road"], types, weighting)
    parts = road_composition(all_road_mix)
    if parts.empty:
        st.info("Road composition requires detections from cameras with a named road in this selection.")
    else:
        roads_with_detections = set(parts["road"])
        ordered_roads = [road for road in roads["road"] if road in roads_with_detections]
        shown = ordered_roads[:12]
        composition = parts[parts["road"].isin(shown)]
        render(composition_chart(composition, shown))
        note = "Bars show shares of all detections at cameras assigned to each road. Related detailed labels are grouped by family."
        if OUTSIDE_SELECTION in set(composition["family"]):
            note += " The gray segment accounts for detections outside the vehicle filter."
        if len(ordered_roads) > len(shown):
            note += f" Showing {len(shown)} of {len(ordered_roads)} roads by selected detections per image."
        st.caption(note)

    st.subheader("Most observed vehicle types by road")
    largest = all_road_mix.groupby("road", observed=True)["detections"].transform("max")
    leading = all_road_mix[all_road_mix["detections"].eq(largest) & largest.gt(0)]
    if leading.empty:
        st.info("No detections match the selected vehicle types on named roads.")
    else:
        columns = ["road", "vehicle_type", "detections", "share", "vehicles_per_image", "images"]
        table(leading.sort_values(["road", "vehicle_type"])[columns])

    if not roads.empty:
        with st.expander("Variation across observed camera-hours"):
            selected = roads["road"].head(12).tolist()
            observed = known[known["road"].isin(selected) & known["images"].gt(0)]
            observations = observed.assign(vehicles_per_image=observed[types].sum(axis=1).div(observed["images"]))
            render(road_box_plot(observations, selected))
            st.caption("The boxes show the middle half of camera-hour averages, the line marks the median, "
                       "and whiskers span the full observed range. Each camera-hour contributes one value.")

    breakdown(cells, types, weighting)


def breakdown(cells, types, weighting):
    levels = {
        "Road": ["road"], "Camera": ["camera_id", "camera_name", "road"], "Date": ["date"], "Hour": ["hour"],
        "Date and hour": ["date", "hour"], "Road, date and hour": ["road", "date", "hour"],
        "Camera, date and hour": ["camera_id", "camera_name", "road", "date", "hour"],
    }
    with st.expander("Detailed breakdown and CSV export"):
        level = st.selectbox("Group vehicle types by", list(levels))
        mix = type_mix(cells, levels[level], types, weighting)
        st.caption("Blank averages indicate no analyzed images. Shares require at least one detection of any type.")
        table(mix)
        st.download_button("Download breakdown CSV", mix.to_csv(index=False).encode("utf-8-sig"),
                           file_name="bangkok_vehicle_type_breakdown.csv", mime="text/csv")


def coverage(cells):
    st.subheader("Sampling coverage")
    counts = cells.assign(observed_camera_hours=cells["images"].gt(0).astype(int), camera_hours=1)
    columns = ["images", "zero_vehicle_images", "observed_camera_hours", "camera_hours", "rejected_images"]
    has_archive = cells["raw_images"].notna().any()
    if has_archive:
        counts["other_unprocessed"] = counts["raw_images"] - counts["images"] - counts["rejected_images"]
        columns += ["raw_images", "other_unprocessed"]
    daily = counts.groupby("date", observed=True)[columns].sum().reset_index()
    chart = alt.Chart(daily).mark_bar(color=SEQUENTIAL[-2]).encode(
        x=alt.X("date:O", title="Date (Bangkok)", sort="ascending", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("images:Q", title="Images analyzed", scale=alt.Scale(zero=True)),
        tooltip=[alt.Tooltip("date:N", title="Date"), IMAGES_TOOLTIP, HOURS_TOOLTIP],
    ).properties(height=195)
    render(chart_style(chart))
    table(daily)
    st.caption("Selected camera-hours include all cameras, dates, and hours in the filters. Known rejects come from the rejection log.")
    if has_archive:
        st.caption("Archive coverage shows recorded images without results. Missing captures outside the archive require a capture schedule.")
    else:
        st.info("Archive totals are unavailable. Rebuild with the raw image directory to include them.")


def main():
    st.set_page_config(page_title="Bangkok CCTV Traffic Analysis", layout="wide")
    st.title("Bangkok CCTV Traffic Analysis")
    st.caption("Vehicle detections in sampled images · Bangkok local time (UTC+7)")
    if not DEFAULT_OUTPUT.is_file():
        st.error("Build the dataset first with python src/traffic_analysis.py. See README.md for the source options.")
        st.stop()

    data = load_cells(DEFAULT_OUTPUT, DEFAULT_OUTPUT.stat().st_mtime_ns)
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
    cells = filter_cells(data, scope, hour_range, weekdays, roads_selected, cameras_selected)
    if cells.empty:
        st.info("No dates and cameras match these filters. Adjust the date, day of week, or location selection.")
        return

    days = ", ".join(day_abbr[index] for index in sorted(weekdays))
    day_scope = f" · {days}" if weekdays else ""
    start, end = scope
    st.caption(f"{start:%d %b %Y} – {end:%d %b %Y} · {hour_range[0]:02d}:00–{hour_range[1]:02d}:59{day_scope} · {weighting}")
    if not cells["images"].gt(0).any():
        st.warning("No analyzed images match these filters. Coverage shows the available sampling information.")
    if view != "YOLO classes":
        st.caption(f"{cells['accepted_labels'].sum():,} of {cells['vehicles'].sum():,} detections have accepted detailed "
                   "labels in this scope. The remaining detections use their YOLO classes.")

    color = selection_color(types)
    camera_stats = summarize(cells, ["camera_id"], types, weighting).merge(cameras, on="camera_id", validate="one_to_one")
    road_stats = summarize(cells, ["road"], types, weighting)
    roads = road_stats[road_stats["road"].ne(UNKNOWN_ROAD)].dropna(subset=["vehicles_per_image"])
    roads = roads.sort_values(["vehicles_per_image", "road"], ascending=[False, True])
    map_scale = rate_ceiling(data["vehicles"].div(data["images"].where(data["images"].gt(0))))

    summary_tab, spatial_tab, time_tab, road_tab, coverage_tab = st.tabs(
        ["Overview", "Spatial Analysis", "Temporal Analysis", "Road and Vehicle Analysis", "Coverage"]
    )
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
