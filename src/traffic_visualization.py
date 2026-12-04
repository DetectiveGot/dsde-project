"""Visual encodings and display-only summaries for the CCTV dashboard."""

from math import cos, log2, radians

import altair as alt
import pandas as pd
import pydeck as pdk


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


def filter_cells(data, date_range, hour_range, weekdays=(), roads=(), camera_ids=()):
    start, end = (day.isoformat() for day in date_range)
    mask = data["date"].between(start, end) & data["hour"].between(*hour_range)
    if weekdays:
        mask &= data["weekday"].isin(weekdays)
    if roads:
        mask &= data["road"].isin(roads)
    if camera_ids:
        mask &= data["camera_id"].isin(camera_ids)
    return data.loc[mask]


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


def camera_map(mappable, scale_max, color):
    """Encode positive averages by symbol area on a stable, dataset-wide scale."""
    data = mappable.copy()
    rate = data["vehicles_per_image"]
    data["marker_radius"] = MAP_MAX_RADIUS * rate.div(scale_max).pow(0.5)
    data["mean_label"] = rate.map(lambda value: format_metric(value, ".2f"))
    data["detection_label"] = data["detections"].where(data["images"].gt(0)).map(format_metric)
    data["image_label"] = data["images"].map(format_metric)
    data["status"] = data["images"].gt(0).map({True: "Observed", False: "No processed images"})
    fields = ["camera_id", "camera_name", "road", "latitude", "longitude", "marker_radius",
              "mean_label", "detection_label", "image_label", "status"]
    south, north = data["latitude"].min(), data["latitude"].max()
    west, east = data["longitude"].min(), data["longitude"].max()
    latitude, longitude = (south + north) / 2, (west + east) / 2
    span = max(east - west, (north - south) / cos(radians(latitude)), 0.015625)
    view = pdk.ViewState(latitude=latitude, longitude=longitude,
                         zoom=min(14, max(10, 10 + log2(0.25 / span))), min_zoom=10, max_zoom=18)
    options = {"get_position": "[longitude, latitude]", "radius_units": "'pixels'", "pickable": True, "opacity": 0.8}
    rgb = [int(color[index:index + 2], 16) for index in (1, 3, 5)]
    positive = pdk.Layer("ScatterplotLayer", data.loc[rate.gt(0), fields], id="positive-rate",
                         get_radius="marker_radius", get_fill_color=[*rgb, 200], **options)
    statuses = [field for field in fields if field != "marker_radius"]
    zero = pdk.Layer("ScatterplotLayer", data.loc[rate.eq(0), statuses], id="observed-zero", get_radius=3,
                     get_fill_color=[255, 255, 255], get_line_color=rgb, stroked=True,
                     line_width_units="'pixels'", get_line_width=1.4, **options)
    missing = pdk.Layer("ScatterplotLayer", data.loc[rate.isna(), statuses], id="missing-observation", get_radius=3,
                        get_fill_color=[140, 151, 165], **options)
    return pdk.Deck(layers=[missing, zero, positive], initial_view_state=view, map_style=pdk.map_styles.LIGHT,
                    views=[pdk.View(type="MapView", controller={"scrollZoom": True})],
                    tooltip={"text": "Camera {camera_id} · {camera_name}\n{road}\n{status}\n"
                                     "Detections per image: {mean_label}\nVehicle detections: {detection_label}\n"
                                     "Images analyzed: {image_label}"})
