"""Interactive analysis of vehicle detections in Bangkok CCTV snapshots."""

from calendar import day_abbr, day_name
from datetime import date
import os
from pathlib import Path

import altair as alt
import duckdb
import pandas as pd
import streamlit as st

from src.lakehouse_dashboard import TABS as LAKE_TABS, gold_frame, render_tabs
from src.traffic_analysis import (
    DEFAULT_OUTPUT, DETAIL_PREFIX, EQUAL_HOURS, EQUAL_IMAGES, UNKNOWN_ROAD, YOLO_COLUMNS,
    matched_camera_hours, summarize, type_mix,
)
from src.traffic_insights import RAIN_THRESHOLD_MM, findings, rain_comparison, rainy_hours
from src.traffic_visualization import (
    HOUR, HOURS_TOOLTIP, IMAGES_TOOLTIP, MAP_MAX_RADIUS, OUTSIDE_SELECTION, RATE, SEQUENTIAL,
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
    data = pd.read_csv(path, dtype={col: "string" for col in
                                   ("camera_id", "date", "location_detail_en", "road_class", "osm_road_name",
                                    "reviewed_road_label")})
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
        symbols = []
        for proportion in (0.1, 0.4, 1):
            diameter = 2 * MAP_MAX_RADIUS * proportion ** 0.5
            symbols.append(f'<span style="display:inline-block;border-radius:50%;width:{diameter:.1f}px;'
                           f'height:{diameter:.1f}px;background:{color};opacity:.8;vertical-align:middle"></span> '
                           f'{map_scale * proportion:.1f}')
        st.markdown("**Detections per image** &nbsp; " + " &emsp; ".join(symbols), unsafe_allow_html=True)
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
    elif "dataset_version" in cells and cells["dataset_version"].eq("independent_pilot").all():
        st.caption("Full-archive denominators are omitted for this pilot sample.")
    else:
        st.info("Archive totals are unavailable. Rebuild with the raw image directory to include them.")


def insight_rows(records, title="Period"):
    rows = pd.DataFrame(records).rename(columns={
        "period": title, "images": "Analyzed images", "detections": "Detections", "camera_hours": "Camera-hours",
        "detections_per_image": RATE, "distinct_grid_hours": "Weather grid hours", "cameras": "Cameras",
    })
    st.dataframe(rows, column_config={RATE: st.column_config.NumberColumn(RATE, format="%.2f")},
                 hide_index=True, width="stretch")


def weather_comparison(cells, types):
    st.subheader("Rainy vs. dry grid hours")
    st.caption(f"Rainy is at least {RAIN_THRESHOLD_MM:g} mm of precipitation in the shared Open-Meteo ERA5 grid. "
               "This comparison shows both conditions within the other selected filters. Missing weather is excluded.")
    result = rain_comparison(cells, types)
    if result is None:
        st.info("The comparison needs analyzed images on rainy and dry dates for the same camera and clock hour.")
        return
    rows = pd.DataFrame(result["periods"]).replace({"period": {"Wet grid hour": "Rainy", "Dry grid hour": "Dry"}})
    bars = rows.rename(columns={"detections_per_image": "vehicles_per_image", "camera_hours": "observed_camera_hours"})
    render(rate_bars(bars, "period", "Weather", rate_ceiling(bars["vehicles_per_image"]), selection_color(types)))
    insight_rows(rows, "Weather")
    st.caption(f"{format_metric(result['matched_camera_clock_hours'])} camera and clock-hour pairs contribute equally. "
               "The grid describes shared weather exposure. Camera visibility and detection errors can affect the difference.")


def insights(cells, types):
    st.subheader("Findings for the selected scope")
    if not cells["images"].gt(0).any():
        st.info("Findings require analyzed images in the selected scope.")
        return
    selected = [column for column in types if column in YOLO_COLUMNS]
    if not selected:
        st.caption("This view uses the four coarse YOLO classes while detailed labels are selected elsewhere.")
    evidence = findings(cells, selected or YOLO_COLUMNS)
    st.caption("The comparisons use matched samples and equal camera-hour rates. Image counts are shown alongside rates.")

    composition = evidence["composition"]
    st.markdown("**Which vehicle types are most visible?**")
    if composition["all_detections"]:
        top, point = max(composition["classes"].items(), key=lambda pair: pair[1]["detections"])
        st.write(f"{top} led the selected classes with {format_metric(point['detections'])} detections, "
                 f"or {point['share']:.1%} of all detections across {format_metric(composition['images'])} analyzed images. "
                 "Use the mix to choose which categories to review. Camera framing and detection errors affect the shares.")
    else:
        st.info("The selected analyzed images have zero detections, so composition is unavailable.")

    st.markdown("**How do morning and evening windows compare?**")
    morning = evidence["morning_evening"]
    if morning:
        insight_rows(morning["periods"])
        st.caption(f"{format_metric(morning['matched_camera_dates'])} camera-date pairs have all six hours. "
                   "Use these windows for comparable spot-checks. Incomplete pairs are excluded.")
    else:
        st.info("A comparison requires the three morning and three evening hours at the same camera on the same date.")

    st.markdown("**How does the weekday sample compare with the weekend?**")
    weekday = evidence["weekday_weekend"]
    if weekday:
        insight_rows(weekday["periods"])
        st.caption(f"{format_metric(weekday['camera_clock_hour_pairs_per_day'])} camera and clock-hour pairs recur on all "
                   f"{weekday['weekday_dates'] + weekday['weekend_dates']} selected dates. Use this to compare the sampled "
                   "days. Recurring weekly patterns require more weeks.")
    else:
        st.info("Weekday and weekend dates need a common set of observed camera-hours.")

    if evidence["verified_road_classes"]:
        st.markdown("**How do views on corroborated road classes compare?**")
        insight_rows(evidence["verified_road_classes"], "OSM road class")
        st.caption("This comparison includes cameras with matching official name and nearby OSM geometry. "
                   "Camera placement and field of view vary between classes.")
    if "financial_holiday" in cells:
        holiday_dates = cells.loc[cells["financial_holiday"].eq(True), "date"].nunique()
        covered = cells.loc[cells["financial_holiday"].notna(), "date"].nunique()
        st.caption(f"The Bank of Thailand circular covers {covered} selected dates, with {holiday_dates} financial holidays. "
                   "Holiday context alone cannot establish a difference in detections.")
    if "precipitation" in cells:
        st.caption("Sources: Open-Meteo ERA5; Bank of Thailand Circular 31/2568; © OpenStreetMap contributors, ODbL.")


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
        "Baseline · inherited detections": DEFAULT_OUTPUT,
        "Enriched baseline · inherited detections": DEFAULT_OUTPUT.with_name("camera_hour_external.csv.gz"),
        "Enriched independent full archive": DEFAULT_OUTPUT.with_name("camera_hour_independent_external.csv.gz"),
        "Independent full archive": DEFAULT_OUTPUT.with_name("camera_hour_independent.csv.gz"),
        "Independent pilot": pilot_dir / "camera_hour.csv.gz",
        "Enriched independent pilot": pilot_dir / "camera_hour_external.csv.gz",
    }
    available = {label: path for label, path in datasets.items() if path.is_file()}
    if gold is not None:
        available = {"Gold · independent full archive": None, **available}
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
    camera_stats = summarize(cells, ["camera_id"], types, weighting).merge(cameras, on="camera_id", validate="one_to_one")
    road_stats = summarize(cells, ["road"], types, weighting)
    roads = road_stats[road_stats["road"].ne(UNKNOWN_ROAD)].dropna(subset=["vehicles_per_image"])
    roads = roads.sort_values(["vehicles_per_image", "road"], ascending=[False, True])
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
