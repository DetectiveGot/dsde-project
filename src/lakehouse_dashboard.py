"""Streamlit catalogue, quality, evaluation, and relationship views."""

import json

import altair as alt
import duckdb
from PIL import Image, ImageDraw
import streamlit as st

from src.cctv_ingest import RAW_DIR
from src.lakehouse import LAYERS, open_lake, preview, snapshots
from src.model_evaluation import template
from src.traffic_visualization import VEHICLE_COLORS, chart_style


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


def render_tabs(directory, tabs):
    with open_lake(directory) as lake:
        for tab, view in zip(tabs, (lakehouse_explorer, quality_view, model_evaluation_view, relationships_view)):
            with tab:
                view(lake)
