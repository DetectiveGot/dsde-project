"""Altair charts, PyDeck maps, and views used by the Streamlit dashboard."""

from datetime import date
import json
from math import cos, log2, radians

import altair as alt
import duckdb
import pandas as pd
from PIL import Image, ImageDraw
import pydeck as pdk
import streamlit as st

from src._common import RAW_DIR
from src.data_analysis import (
    RAIN_THRESHOLD_MM, YOLO_COLUMNS, findings, matched_camera_hours, rain_comparison, summarize, type_mix,
)
from src.data_engineering import LAYERS, open_lake, preview, snapshots
from src.model_evaluation import template
from src.spatial_analysis import LOCATION_FIELDS, UNKNOWN_ROAD


# Shared colors, units, and scales

VEHICLE_COLORS = {
    "Car": "#0072B2", "Motorcycle": "#E69F00", "Truck": "#009E73",
    "Bus": "#CC79A7", "Van": "#56B4E9", "Other": "#949494",
}


DETAIL_FAMILIES = {
    "Sedan": "Car", "SUV / PPV": "Car", "Taxi": "Car", "Pickup Truck": "Truck",
    "Box / Delivery Truck": "Truck", "Heavy Truck / Lorry": "Truck", "City Bus": "Bus",
    "Van / Minibus": "Van", "Tuk-Tuk": "Other",
}


OUTSIDE_SELECTION = "Outside vehicle filter"


MISSING = "#DADFE5"


SEQUENTIAL = ["#EDF7FC", "#A5CCE3", "#4389B5", "#155B85", "#073A5A"]


RATE = "Detections per image"


HOUR = "Hour (Bangkok)"


MAP_MAX_RADIUS = 13


CLUSTER_EPS_DEGREES = 0.012   # about 1.3 km, same as the Colab DBSCAN cell
CLUSTER_MIN_CAMERAS = 3
CLUSTER_COLORS = ["#E6194B", "#3CB44B", "#0082C8", "#F58231", "#911EB4",
                  "#46C8DC", "#F032E6", "#9A6324", "#008080", "#808000"]
NOISE_COLOR = "#8C97A5"


RATE_TOOLTIP = alt.Tooltip("vehicles_per_image:Q", title=RATE, format=".2f")


IMAGES_TOOLTIP = alt.Tooltip("images:Q", title="Images analyzed", format=",d")


DETECTIONS_TOOLTIP = alt.Tooltip("detections:Q", title="Vehicle detections", format=",d")


HOURS_TOOLTIP = alt.Tooltip("observed_camera_hours:Q", title="Observed camera-hours", format=",d")


def vehicle_family(label):
    base = label.split(":", 1)[-1].removesuffix(" (YOLO)")
    return DETAIL_FAMILIES.get(base, base if base in VEHICLE_COLORS else "Other")


def selection_color(type_columns):
    families = {vehicle_family(label) for label in type_columns}
    return VEHICLE_COLORS[next(iter(families))] if len(families) == 1 else SEQUENTIAL[-2]


def format_metric(value, spec=",d"):
    if pd.isna(value):
        return "—"
    return format(int(value) if spec.endswith("d") else value, spec)


def rate_ceiling(*series):
    values = pd.concat(series).dropna()
    return max(float(values.max()), 1.0) if not values.empty else 1.0


def chart_style(chart):
    return (chart.configure_view(stroke=None)
            .configure_axis(gridColor="#E8EDF2", domain=False, tickColor="#CBD5E1",
                            labelColor="#475569", titleColor="#334155", labelPadding=5, titlePadding=10)
            .configure_legend(labelColor="#475569", titleColor="#334155", orient="top", padding=6))


def family_color(families, show_legend=False):
    palette = {**VEHICLE_COLORS, OUTSIDE_SELECTION: MISSING}
    domain = list(palette)
    shown = set(families)
    legend = alt.Legend(values=[family for family in domain if family in shown], columns=4) if show_legend else None
    return alt.Color("family:N", title="Vehicle family", scale=alt.Scale(domain=domain, range=list(palette.values())),
                     legend=legend)


# Bar charts

def vehicle_bars(mix):
    mix = mix.assign(family=mix["vehicle_type"].map(vehicle_family))
    chart = alt.Chart(mix).mark_bar().encode(
        x=alt.X("share:Q", title="Share of all detections", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        y=alt.Y("vehicle_type:N", title=None, sort="-x", axis=alt.Axis(labelLimit=230)),
        color=family_color(mix["family"]),
        tooltip=[alt.Tooltip("vehicle_type:N", title="Vehicle type"), DETECTIONS_TOOLTIP, IMAGES_TOOLTIP,
                 alt.Tooltip("share:Q", title="Share of all detections", format=".1%"), RATE_TOOLTIP],
    ).properties(height=max(136, 25 * len(mix)))
    return chart_style(chart)


def rate_bars(stats, field, title, ceiling, color):
    chart = alt.Chart(stats).mark_bar(color=color).encode(
        x=alt.X("vehicles_per_image:Q", title=RATE, scale=alt.Scale(domain=[0, ceiling])),
        y=alt.Y(field=field, type="nominal", title=None, sort="-x", axis=alt.Axis(labelLimit=195)),
        tooltip=[alt.Tooltip(field=field, type="nominal", title=title), RATE_TOOLTIP,
                 DETECTIONS_TOOLTIP, IMAGES_TOOLTIP, HOURS_TOOLTIP],
    ).properties(height=max(120, 24 * len(stats)))
    return chart_style(chart)


def road_composition(mix):
    """Combine detailed labels into families and retain the all-detections denominator."""
    rows = mix.assign(family=mix["vehicle_type"].map(vehicle_family))
    parts = rows.groupby(["road", "family"], observed=True).agg(
        detections=("detections", "sum"), vehicles=("vehicles", "first"), images=("images", "first"),
    ).reset_index()
    selected = parts.groupby("road", observed=True).agg(
        vehicles=("vehicles", "first"), images=("images", "first"), detections=("detections", "sum"),
    ).reset_index()
    outside = selected.assign(family=OUTSIDE_SELECTION, detections=selected["vehicles"] - selected["detections"])
    parts = pd.concat([parts, outside], ignore_index=True)
    parts = parts.loc[parts["detections"].gt(0)].copy()
    parts["share"] = parts["detections"].div(parts["vehicles"])
    order = {family: position for position, family in enumerate([*VEHICLE_COLORS, OUTSIDE_SELECTION])}
    return parts.assign(stack_order=parts["family"].map(order))


def composition_chart(parts, ordered_roads):
    chart = alt.Chart(parts).mark_bar().encode(
        x=alt.X("share:Q", title="Share of all detections", stack="zero", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        y=alt.Y("road:N", title=None, sort=ordered_roads, axis=alt.Axis(labelLimit=205)),
        color=family_color(parts["family"], show_legend=True), order=alt.Order("stack_order:Q"),
        tooltip=[alt.Tooltip("road:N", title="Road"), alt.Tooltip("family:N", title="Vehicle family"),
                 alt.Tooltip("share:Q", title="Share of all detections", format=".1%"),
                 DETECTIONS_TOOLTIP, alt.Tooltip("vehicles:Q", title="All road detections", format=",d"), IMAGES_TOOLTIP],
    ).properties(height=max(120, 26 * parts["road"].nunique()))
    return chart_style(chart)


# Line charts

def time_line(stats, period, ceiling, color, height=225):
    # A skipped day or an unobserved hour breaks the series and leaves observed zeros visible.
    points = stats.dropna(subset=["vehicles_per_image"]).sort_values(period).copy()
    index = points[period] if period == "hour" else pd.to_datetime(points[period]).map(lambda day: day.toordinal())
    points["segment"] = index.diff().ne(1).cumsum()
    if period == "hour":
        points["time_label"] = points["hour"].map("{:02d}:00".format)
        hours = stats["hour"].sort_values().unique().tolist()
        x = alt.X("hour:Q", title=HOUR, scale=alt.Scale(domain=[hours[0] - 0.35, hours[-1] + 0.35], nice=False),
                  axis=alt.Axis(values=hours[::2] if len(hours) > 10 else hours,
                                labelExpr="format(datum.value, '02d') + ':00'", labelOverlap="greedy", grid=False))
    else:
        points["time_label"] = points["date"]
        x = alt.X("date:T", title="Date (Bangkok)", scale=alt.Scale(type="utc"),
                  axis=alt.Axis(format="%b %d", tickCount="day", labelOverlap="greedy", grid=False))
    chart = alt.Chart(points).mark_line(color=color, point=True).encode(
        x=x, y=alt.Y("vehicles_per_image:Q", title=RATE, scale=alt.Scale(domain=[0, ceiling])),
        detail="segment:N",
        tooltip=[alt.Tooltip("time_label:N", title=HOUR if period == "hour" else "Date"),
                 RATE_TOOLTIP, DETECTIONS_TOOLTIP, IMAGES_TOOLTIP, HOURS_TOOLTIP],
    ).properties(height=height)
    return chart_style(chart)


# Box plots

def road_box_plot(cell_rates, ordered_roads):
    grouped = cell_rates.groupby("road", observed=True)["vehicles_per_image"]
    boxes = grouped.agg(minimum="min", median="median", maximum="max", observations="size")
    boxes["lower_quartile"] = grouped.quantile(0.25)
    boxes["upper_quartile"] = grouped.quantile(0.75)
    base = alt.Chart(boxes.reset_index()).encode(
        y=alt.Y("road:N", title=None, sort=ordered_roads, axis=alt.Axis(labelLimit=205)),
        tooltip=[alt.Tooltip("road:N", title="Road"),
                 alt.Tooltip("observations:Q", title="Observed camera-hours", format=",d"),
                 alt.Tooltip("minimum:Q", title="Minimum", format=".2f"),
                 alt.Tooltip("lower_quartile:Q", title="25th percentile", format=".2f"),
                 alt.Tooltip("median:Q", title="Median", format=".2f"),
                 alt.Tooltip("upper_quartile:Q", title="75th percentile", format=".2f"),
                 alt.Tooltip("maximum:Q", title="Maximum", format=".2f")],
    )
    whiskers = base.mark_rule(color="#64748B").encode(x=alt.X("minimum:Q", title=RATE), x2="maximum:Q")
    middle = base.mark_bar(size=12, color=SEQUENTIAL[1]).encode(
        x=alt.X("lower_quartile:Q", title=RATE), x2="upper_quartile:Q",
    )
    median = base.mark_tick(size=16, color=SEQUENTIAL[-1]).encode(x=alt.X("median:Q", title=RATE))
    return chart_style((whiskers + middle + median).properties(height=max(105, 24 * len(boxes))))


# Heatmaps

def hour_heatmap(stats, row, title, ceiling, order="ascending"):
    has_images = stats["images"].gt(0)
    rows = stats.assign(hour_label=stats["hour"].map("{:02d}:00".format),
                        status=has_images.map({True: "Observed", False: "No analyzed images"}),
                        detections=stats["detections"].where(has_images))
    base = alt.Chart(rows).encode(
        x=alt.X("hour_label:O", title=HOUR, sort="ascending", axis=alt.Axis(labelAngle=0, labelOverlap="greedy")),
        y=alt.Y(field=row, type="nominal", title=title, sort=order, axis=alt.Axis(labelLimit=210)),
        tooltip=[alt.Tooltip(field=row, type="nominal", title=title), alt.Tooltip("hour_label:O", title=HOUR),
                 alt.Tooltip("status:N", title="Coverage"), RATE_TOOLTIP, DETECTIONS_TOOLTIP, IMAGES_TOOLTIP],
    )
    missing = base.mark_rect(color=MISSING, stroke="white", strokeWidth=0.65)
    observed = base.transform_filter("datum.images > 0").mark_rect(stroke="white", strokeWidth=0.65).encode(
        color=alt.Color("vehicles_per_image:Q", title=RATE, scale=alt.Scale(domain=[0, ceiling], range=SEQUENTIAL)),
    )
    return chart_style((missing + observed).properties(height=max(125, 25 * rows[row].nunique())))


# Correlation matrices and relationship charts

def relationships_view(lake):
    st.caption("These summaries use the full Gold scope. Each weather dot is one shared ERA5 grid hour. "
               "The normalized rate subtracts each camera's typical rate for its clock hour before averaging across cameras.")
    st.subheader("Correlations across weather grid hours")
    method = st.radio("Correlation", ["pearson", "spearman"], horizontal=True, format_func=str.title)
    data = frame(lake, "correlations")
    base = alt.Chart(data).encode(x=alt.X("x:N", title=None, axis=alt.Axis(labelAngle=-25)), y=alt.Y("y:N", title=None))
    colored = base.mark_rect().encode(color=alt.Color(f"{method}:Q", scale=alt.Scale(domain=[-1, 1], scheme="redblue")),
                                      tooltip=["x", "y", alt.Tooltip(f"{method}:Q", format=".3f"), "grid_hours"])
    labels = base.mark_text().encode(text=alt.Text(f"{method}:Q", format=".2f"))
    st.altair_chart(chart_style(colored + labels), width="stretch")
    st.caption("Each coefficient uses complete pairs. Missing or constant variables yield blank coefficients.")
    exposure = frame(lake, "weather_exposure")
    for pane, field, title in zip(st.columns(2), ("precipitation", "temperature_2m"), ("Rainfall (mm)", "Temperature (°C)")):
        with pane:
            chart = alt.Chart(exposure).mark_circle(size=55, opacity=.65).encode(
                x=alt.X(field + ":Q", title=title), y=alt.Y("normalized_rate:Q", title="Rate difference"),
                tooltip=["date:N", "hour:Q", f"{field}:Q", "normalized_rate:Q", "cameras:Q", "images:Q"],
            )
            st.altair_chart(chart_style(chart), width="stretch")
    st.subheader("Vehicle detections per image by hour")
    heat = alt.Chart(frame(lake, "hour_vehicle")).mark_rect().encode(
        x=alt.X("hour:O", title="Bangkok clock hour"), y=alt.Y("vehicle_type:N", title="Vehicle"),
        color=alt.Color("detections_per_image:Q", title="Detections per image"),
        tooltip=["hour:O", "vehicle_type:N", "detections_per_image:Q", "camera_hours:Q", "images:Q", "cameras:Q"],
    )
    st.altair_chart(chart_style(heat), width="stretch")
    st.subheader("Vehicle composition by confirmed road class")
    road = alt.Chart(frame(lake, "road_class_composition")).mark_bar().encode(
        y=alt.Y("road_class:N", title="Road class"), x=alt.X("share:Q", stack="zero", axis=alt.Axis(format="%")),
        color=alt.Color("vehicle_type:N", scale=alt.Scale(domain=list(VEHICLE_COLORS), range=list(VEHICLE_COLORS.values()))),
        tooltip=["road_class:N", "vehicle_type:N", alt.Tooltip("share:Q", format=".1%"), "images:Q", "cameras:Q"],
    )
    st.altair_chart(chart_style(road), width="stretch")
    for pane, name, title in zip(st.columns(2), ("weekday_comparison", "weather_comparison"),
                                 ("Matched weekday and weekend", "Matched rainy and dry")):
        with pane:
            st.subheader(title)
            matched = frame(lake, name)
            if len(matched) < 2:
                st.info("The archive needs matched observations for both periods.")
            else:
                st.dataframe(matched, hide_index=True, width="stretch")


# Maps

def location_clusters(data):
    """DBSCAN on camera coordinates. Clusters are numbered 1, 2, ... from largest; -1 is outside any cluster."""
    try:
        from sklearn.cluster import DBSCAN
    except ImportError:
        return pd.Series(-1, index=data.index)
    labels = pd.Series(DBSCAN(eps=CLUSTER_EPS_DEGREES, min_samples=CLUSTER_MIN_CAMERAS)
                       .fit(data[["latitude", "longitude"]]).labels_, index=data.index)
    order = labels[labels.ge(0)].value_counts().index
    return labels.map({old: new for new, old in enumerate(order, start=1)}).fillna(-1).astype(int)


def cluster_hex(cluster):
    return NOISE_COLOR if cluster < 0 else CLUSTER_COLORS[(cluster - 1) % len(CLUSTER_COLORS)]


def rgb(hex_color):
    return [int(hex_color[index:index + 2], 16) for index in (1, 3, 5)]


def camera_map(data, scale_max):
    """Color = location cluster (DBSCAN). Area = detections per image on a stable, dataset-wide scale."""
    data = data.copy()
    rate = data["vehicles_per_image"]
    data["marker_radius"] = MAP_MAX_RADIUS * rate.div(scale_max).pow(0.5)
    data["fill"] = data["cluster"].map(lambda cluster: [*rgb(cluster_hex(cluster)), 210])
    data["cluster_label"] = data["cluster"].map(lambda cluster: "Outside clusters" if cluster < 0 else f"Cluster {cluster}")
    data["mean_label"] = rate.map(lambda value: format_metric(value, ".2f"))
    data["detection_label"] = data["detections"].where(data["images"].gt(0)).map(format_metric)
    data["image_label"] = data["images"].map(format_metric)
    data["status"] = data["images"].gt(0).map({True: "Observed", False: "No processed images"})
    fields = ["camera_id", "camera_name", "road", "latitude", "longitude", "marker_radius", "fill",
              "cluster_label", "mean_label", "detection_label", "image_label", "status"]
    south, north = data["latitude"].min(), data["latitude"].max()
    west, east = data["longitude"].min(), data["longitude"].max()
    latitude, longitude = (south + north) / 2, (west + east) / 2
    span = max(east - west, (north - south) / cos(radians(latitude)), 0.015625)
    view = pdk.ViewState(latitude=latitude, longitude=longitude,
                         zoom=min(14, max(10, 10 + log2(0.25 / span))), min_zoom=10, max_zoom=18)
    options = {"get_position": "[longitude, latitude]", "radius_units": "'pixels'", "pickable": True}
    positive = pdk.Layer("ScatterplotLayer", data.loc[rate.gt(0), fields], id="positive-rate",
                         get_radius="marker_radius", get_fill_color="fill", stroked=True,
                         get_line_color=[255, 255, 255], line_width_units="'pixels'", get_line_width=0.8, **options)
    statuses = [field for field in fields if field != "marker_radius"]
    zero = pdk.Layer("ScatterplotLayer", data.loc[rate.eq(0), statuses], id="observed-zero", get_radius=3,
                     get_fill_color=[255, 255, 255], get_line_color="fill", stroked=True,
                     line_width_units="'pixels'", get_line_width=1.4, **options)
    missing = pdk.Layer("ScatterplotLayer", data.loc[rate.isna(), statuses], id="missing-observation", get_radius=3,
                        get_fill_color=[140, 151, 165], **options)
    return pdk.Deck(layers=[missing, zero, positive], initial_view_state=view, map_style=pdk.map_styles.LIGHT,
                    views=[pdk.View(type="MapView", controller={"scrollZoom": True})],
                    tooltip={"text": "{cluster_label}\nCamera {camera_id} · {camera_name}\n{road}\n{status}\n"
                                     "Detections per image: {mean_label}\nVehicle detections: {detection_label}\n"
                                     "Images analyzed: {image_label}"})


def chip(hex_color, diameter=11):
    return (f'<span style="display:inline-block;border-radius:50%;width:{diameter:.1f}px;height:{diameter:.1f}px;'
            f'background:{hex_color};opacity:.85;vertical-align:middle"></span>')


def cluster_summary(points):
    grouped = points.groupby("cluster")
    summary = grouped.agg(cameras=("camera_id", "count"), detections=("detections", "sum"), images=("images", "sum"))
    summary["vehicles_per_image"] = summary["detections"].div(summary["images"].where(summary["images"].gt(0)))
    summary = summary.reset_index().sort_values("cluster", key=lambda c: c.where(c.ge(0), 10**6))
    summary["cluster"] = summary["cluster"].map(lambda c: "Outside clusters" if c < 0 else f"Cluster {c}")
    return summary.rename(columns={"cluster": "Cluster", "cameras": "Cameras"})


# Streamlit views for traffic patterns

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
        classified_composition(cells, types)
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


def classified_composition(cells, types):
    """Second chart: only detections with an accepted detailed (SigLIP) label, shares of those detections."""
    classified = [col for col in types if col not in YOLO_COLUMNS and not col.endswith("(YOLO only)")]
    if not classified:
        return
    counts = cells[classified].sum()
    total = counts.sum()
    if not total:
        return
    images = cells["images"].sum()
    mix = pd.DataFrame({
        "vehicle_type": [col.split(":", 1)[-1] for col in classified],
        "detections": counts.values, "images": images,
        "share": counts.values / total,
        "vehicles_per_image": counts.values / images if images else float("nan"),
    })
    mix = mix[mix["detections"].gt(0)]
    st.subheader("Composition of classified vehicles only")
    render(vehicle_bars(mix))
    st.caption(f"Shares use only the {format_metric(total)} detections with an accepted detailed label "
               f"({total / cells['vehicles'].sum():.1%} of all detections in this scope). "
               "Detections that kept only a YOLO class are excluded here.")


def spatial(cameras, roads, color, map_scale):
    st.subheader("Average detections at CCTV locations")
    points = cameras.dropna(subset=["latitude", "longitude"])
    if points.empty:
        st.info("No coordinates are available for the selected cameras.")
    else:
        points = points.assign(cluster=location_clusters(points))
        st.pydeck_chart(camera_map(points, map_scale), height=455)
        symbols = []
        for proportion in (0.1, 0.4, 1):
            symbols.append(f"{chip('#64748B', 2 * MAP_MAX_RADIUS * proportion ** 0.5)} {map_scale * proportion:.1f}")
        clusters = sorted(points["cluster"].unique(), key=lambda c: (c < 0, c))
        legend = [f"{chip(cluster_hex(c))} {'Outside clusters' if c < 0 else f'Cluster {c}'}" for c in clusters]
        st.markdown("**Detections per image** &nbsp; " + " &emsp; ".join(symbols), unsafe_allow_html=True)
        st.markdown("**Location cluster** &nbsp; " + " &emsp; ".join(legend), unsafe_allow_html=True)
        st.caption("Circle area is proportional to detections per image on a fixed scale. Color shows the location "
                   "cluster: DBSCAN groups cameras within about 1.3 km of each other when at least "
                   f"{CLUSTER_MIN_CAMERAS} are close together. Gray color = outside any cluster. "
                   "Hollow circle = observed zero. Small gray dot = no analyzed images.")
        with st.expander("Cluster statistics"):
            st.dataframe(cluster_summary(points), column_config=TABLE_FORMATS, hide_index=True, width="stretch")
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


# DuckLake views for snapshots, quality, and model evaluation

TABS = ("Lakehouse Explorer", "Data Quality", "Model Evaluation", "Relationships")


def gold_frame(directory):
    if (directory / "catalog.ducklake").is_file():
        with open_lake(directory) as lake:
            if lake.table_exists(("gold", "camera_hour")):
                return lake.load_table(("gold", "camera_hour")).scan().to_pandas()
    return None


def frame(lake, name):
    return lake.connection.sql(f"SELECT * FROM cctv.gold.{name}").df()


def lakehouse_explorer(lake):
    history = snapshots(lake)
    st.subheader("Snapshots and commit history")
    st.dataframe(history, hide_index=True, width="stretch")
    layer = st.selectbox("Layer", LAYERS)
    tables = [table for _, table in sorted(lake.list_tables(layer))]
    if not tables:
        st.info("No tables have been committed to this namespace.")
        return
    table = st.selectbox("Table", tables)
    lake_table = lake.load_table((layer, table))
    qualified = lake_table.fully_qualified_name
    st.dataframe(lake.connection.sql(f"DESCRIBE {qualified}").df(), hide_index=True, width="stretch")
    ids = [int(item) for item in history["snapshot_id"]]
    selected = st.selectbox("Snapshot", [None, *ids], format_func=lambda n: "Current" if n is None else str(n))
    with st.expander("Table snapshot details"):
        st.dataframe(lake_table.inspect().snapshots(), hide_index=True, width="stretch")
    try:
        if table == "external_payloads":
            sample = lake_table.scan().select("source_name", "source_sha256").with_limit(100)
            if selected is not None:
                sample = sample.with_snapshot(selected)
            st.caption("External response bytes are preserved in the payload column.")
            rows = sample.to_arrow().to_pandas()
        else:
            rows = preview(lake, layer, table, snapshot_id=selected)
            if "record" in rows:
                if table == "cctv_metadata":
                    rows["record"] = rows["record"].map(
                        lambda text: json.dumps({key: val for key, val in json.loads(text).items() if key != "ip_address"},
                                                ensure_ascii=False))
                rows["record"] = rows["record"].str.slice(0, 800)
                st.caption("Record previews show up to 800 characters. Camera IPs are omitted from this view.")
        st.dataframe(rows, hide_index=True, width="stretch")
    except duckdb.Error as error:
        if selected is None:
            raise
        st.info(f"This table cannot be read at snapshot {selected}. {error}")


def quality_view(lake):
    if not lake.table_exists(("gold", "data_quality")):
        st.info("Run the data quality stage to populate this tab.")
        return
    data = frame(lake, "data_quality")
    st.subheader("Processing and reconciliation")
    cards = st.columns(3)
    for card, metric, title in zip(cards,
                                   ("image_processing_success_rate", "inference_error_rate", "zero_detection_rate"),
                                   ("Archive processed", "Inference error rate", "Zero detections")):
        value = data.loc[data["metric"].eq(metric), "value"].iloc[0]
        card.metric(title, f"{value:.2%}" if value == value else "—")
    metric_names = sorted(data["metric"].unique())
    selected = st.multiselect("Quality metrics", metric_names,
                              default=[name for name in metric_names if "difference" in name or "coverage" in name])
    st.dataframe(data[data["metric"].isin(selected)] if selected else data, hide_index=True, width="stretch")
    st.subheader("Saved detection confidence")
    chart = alt.Chart(frame(lake, "confidence_distribution")).mark_bar().encode(
        x=alt.X("bin_start:Q", title="Confidence", bin="binned"), x2="bin_end:Q",
        y=alt.Y("detections:Q", title="Detections"),
        color=alt.Color("class_name:N", title="YOLO class"),
        tooltip=["class_name:N", "bin_start:Q", "bin_end:Q", "detections:Q"],
    )
    st.altair_chart(chart_style(chart), width="stretch")


def draw_image(lake, path):
    archive = (RAW_DIR / "cctv_images").resolve()
    capture = (archive / path).resolve()
    if not capture.is_relative_to(archive) or not capture.is_file():
        st.warning("This capture is unavailable in the local image archive.")
        return
    with Image.open(capture) as original:
        photo = original.convert("RGB")
    draw = ImageDraw.Draw(photo)
    sql = lake.connection
    for x1, y1, x2, y2, label, score in sql.execute("""
        SELECT x1,y1,x2,y2,class_name,conf FROM cctv.silver.detections WHERE path=? ORDER BY conf
    """, [path]).fetchall():
        color = VEHICLE_COLORS[label.title()]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        draw.text((x1, max(0, y1-11)), f"{label} {score:.2f}", fill="white", stroke_width=1, stroke_fill="black")
    if lake.table_exists(("gold", "model_ground_truth")):
        for x1, y1, x2, y2, label in sql.execute("""
            SELECT x1,y1,x2,y2,class_name FROM cctv.gold.model_ground_truth WHERE path=?
        """, [path]).fetchall():
            draw.rectangle((x1, y1, x2, y2), outline="#F5D90A", width=2)
            draw.text((x1, y1), f"GT {label}", fill="#F5D90A", stroke_width=1, stroke_fill="black")
    st.image(photo, caption="Saved model boxes in class colors. Reviewed ground truth in yellow.", width="stretch")


def model_evaluation_view(lake):
    if not lake.table_exists(("gold", "model_status")):
        st.info("Run the model evaluation stage to populate this tab.")
        return
    status = frame(lake, "model_status").iloc[0]
    st.subheader(status["status"])
    st.caption(f"{status['sample_images']} captures in the sample and {status['reviewed_images']} reviewed. "
               "Detection metrics compare saved boxes with manually reviewed full frames.")
    if status["status"] == "Not Evaluated":
        st.info("Detection scores require full-frame annotations covering every visible target vehicle. "
                "The inherited BKK_CCTV crop labels describe vehicle type and color on selected detections.")
    st.download_button("Download COCO annotation template", json.dumps(template(lake), indent=2),
                       "cctv-ground-truth-template.json", "application/json")
    if status["status"] == "Evaluated":
        if not status["ground_truth_boxes"]:
            st.info("The reviewed frames contain zero labeled vehicles. Average precision is undefined for this sample.")
        st.dataframe(frame(lake, "model_metrics"), hide_index=True, width="stretch")
        confusion = frame(lake, "model_confusion")
        st.subheader("Confusion matrix")
        st.dataframe(confusion.pivot(index="actual", columns="predicted", values="count").fillna(0), width="stretch")
    sample = frame(lake, "model_sample").sort_values(["camera_id", "date", "hour", "path"])
    if sample.empty:
        st.info("No analyzed frames are available.")
        return
    camera = st.selectbox("Sample camera", sample["camera_id"].unique())
    captures = sample[sample["camera_id"].eq(camera)].set_index("path")
    path = st.selectbox("Sample capture", captures.index, format_func=lambda name: (
        f"{captures.loc[name, 'date']} {captures.loc[name, 'hour']:02d}:00 · "
        f"{captures.loc[name, 'lighting']} · {captures.loc[name, 'predicted_stratum']} · {name.split('/')[-1]}"))
    draw_image(lake, path)
    if status["status"] == "Evaluated":
        errors = lake.connection.execute("SELECT * FROM cctv.gold.model_errors WHERE path=?", [path]).df()
        st.dataframe(errors, hide_index=True, width="stretch")


def render_tabs(directory, tabs):
    with open_lake(directory) as lake:
        for tab, view in zip(tabs, (lakehouse_explorer, quality_view, model_evaluation_view, relationships_view)):
            with tab:
                view(lake)
