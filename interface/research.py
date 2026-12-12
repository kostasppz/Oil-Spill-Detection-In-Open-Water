"""Research pages showing recorded experiments and their interpretation."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from .workbench import navigate_button, page_heading


ARCHITECTURES = {
    "CNN": (
        "U-Net style encoder–decoder",
        "Three convolutional stages compress the input. The decoder combines "
        "upsampled features with skip connections to recover boundaries.",
    ),
    "DeepLabV3+": (
        "Residual encoder with atrous spatial pyramid pooling",
        "Parallel dilated convolutions capture patterns at several spatial scales. "
        "The decoder combines that context with low-level image features.",
    ),
    "Hybrid CNN-Transformer": (
        "Convolutional encoder with self-attention",
        "The encoder produces a spatial feature sequence. Transformer layers exchange "
        "information between distant positions before a convolutional decoder restores the mask.",
    ),
}
COMPACT_ARCHITECTURES = {
    "CNN": (
        "Two-resolution convolutional encoder",
        "A convolutional context block operates on a pooled feature grid. The decoder "
        "combines this with full-resolution colour and local contrast to predict each pixel.",
    ),
    "DeepLabV3+": (
        "Compact residual and atrous context model",
        "A residual block feeds three dilated convolutions at rates 1, 2 and 3. Their "
        "responses join pooled global features and finer-scale image features in the decoder.",
    ),
    "Hybrid CNN-Transformer": (
        "Compact convolutional encoder with two-head attention",
        "A single Transformer layer exchanges context across coarse spatial tokens. "
        "The decoder combines those features with local colour and contrast.",
    ),
}
SOURCE_LABELS = {
    "deep_sar": "Deep-SAR (SOS)", "aerial": "Sentinel-1 five-class benchmark",
    "uav": "Drone photographs", "clean_water": "Clean-water photographs",
}

METRICS = {
    "iou": "IoU", "dice": "Dice", "precision": "Precision",
    "recall": "Recall", "accuracy": "Accuracy", "f1_score": "F1",
}
DATASETS = [
    ("Deep-SAR (SOS)", "Satellite radar", "Oil masks", "bitsandlayers/sar-oil-spill-segmentation-dataset-sos/versions/1"),
    ("MKLab oil-spill benchmark", "Sentinel-1 radar", "Oil class from five-class masks", "sanikakulk/oil-spill/versions/1"),
    ("UAV oil-spill dataset", "Drone photographs", "Polygon annotations", "youssefahmedd03/oil-spill/versions/1"),
    ("Intel scene classification", "Sea photographs", "Clean-water controls", "puneet6060/intel-image-classification/versions/2"),
]


def _dataset_table():
    rows = [
        {"Source": name, "Imagery": imagery, "Role": role, "Dataset": f"https://www.kaggle.com/datasets/{handle}"}
        for name, imagery, role, handle in DATASETS
    ]
    st.dataframe(rows, hide_index=True, width="stretch", column_config={
        "Dataset": st.column_config.LinkColumn(display_text="View source")
    })


def overview():
    page_heading(
        "SpillScan", "A research workbench for locating possible oil slicks in open-water imagery.",
        photograph=True,
    )
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Examine an image")
        st.write("Upload imagery or open an example. Review the source, predicted regions and probability map together.")
        navigate_button("Open detector", "Detect Oil Spill", type="primary")
    with right, st.container(border=True):
        st.subheader("Explore the experiments")
        st.write("Inspect loss curves, validation overlap and held-out metrics for each segmentation architecture.")
        navigate_button("View training results", "Training Results")
    st.subheader("Training sources")
    _dataset_table()
    st.caption("Source coverage varies by experiment. The individual run records document the available split counts.")


def architectures(results):
    page_heading("Model architectures", "Three neural networks estimate an oil probability at each image location.")
    compact = _is_compact(results)
    st.caption("Full-data research run · compact models" if compact else "Published baseline · original models")
    for name, (architecture, text) in (COMPACT_ARCHITECTURES if compact else ARCHITECTURES).items():
        with st.container(border=True):
            left, right = st.columns([3, 1])
            with left:
                st.subheader(name)
                st.markdown(f"**{architecture}**")
                st.write(text)
            params = (results or {}).get(name, {}).get("num_parameters")
            if params is not None:
                right.metric("Parameters", f"{params:,}")


def _records(results):
    available = {name: results[name] for name in ARCHITECTURES if name in (results or {})}
    if not available:
        st.info("Training metrics will appear here when an experiment has written its results.")
    return available


def _protocol(record):
    return record.get("protocol", "Legacy baseline")


def _is_compact(results):
    return any(record.get("profile") == "compact" for record in (results or {}).values())


def _source_table(record):
    rows = []
    for source, metrics in record.get("test_by_source", {}).items():
        negative_only = source == "clean_water"
        rows.append({
            "Source": SOURCE_LABELS.get(source, source),
            "Images": metrics.get("images"),
            "IoU": None if negative_only else metrics.get("iou"),
            "Recall": None if negative_only else metrics.get("recall"),
            "Precision": None if negative_only else metrics.get("precision"),
            "Clean-image false alarm rate": metrics.get("clean_image_fpr") if negative_only else None,
        })
    if rows:
        st.subheader("Held-out results by source")
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption("The clean-image rate counts a photograph when at least one pixel crosses the segmentation threshold.")


def _scene_screening(record, results_directory):
    screening = record.get("screening", {})
    test = screening.get("test", {})
    if not test.get("pooled"):
        return
    st.subheader("Whole-image screening on held-out scenes")
    st.write(
        "An alert requires a sufficiently confident region after the model averages eight views. "
        "This table measures the initial screening signal before the app checks whether it can locate a boundary."
    )
    st.caption(
        f"Pixel threshold {screening['pixel_threshold']:.2f} · "
        f"Scene confirmation threshold {screening['confirmation_threshold']:.2f}"
    )
    rows = []
    for source, scores in [("All scenes", test["pooled"]), *test.get("by_source", {}).items()]:
        rows.append({
            "Source": SOURCE_LABELS.get(source, source),
            "Positive scenes": scores["positive_scenes"],
            "True alerts": scores["true_alerts"],
            "Sensitivity": scores["sensitivity"],
            "Negative scenes": scores["negative_scenes"],
            "False alerts": scores["false_alerts"],
            "False alert rate": scores["false_alert_rate"],
        })
    st.dataframe(rows, hide_index=True, width="stretch",
                 column_config={name: st.column_config.NumberColumn(format="percent")
                                for name in ("Sensitivity", "False alert rate")})
    st.caption("A blank rate means that the source has no scenes in the corresponding reference class.")

    path = Path(results_directory) / "full_data" / "localization.json"
    if record.get("model_name") == "DeepLabV3+" and path.is_file():
        study = json.loads(path.read_text(encoding="utf-8"))
        if study["checkpoint_sha256"] == record.get("checkpoint_sha256"):
            scores = study["results"]["current"]["pooled"]
            st.subheader("After the boundary check")
            st.write(
                f"On {scores['scenes']:,} test images the default detector produced localized alerts "
                f"on {scores['confirmed_positive']:,} of {scores['positive_scenes']:,} positive scenes "
                f"and {scores['confirmed_negative']} of {scores['negative_scenes']} negative scenes. "
                f"It withheld a region on {scores['unresolved_localizations']} images with broad scores. "
                f"Display-mask IoU was {scores['pooled_roi_iou']:.3f}."
            )


def _baseline_comparison(records, results_directory):
    path = Path(results_directory) / "published_baselines.json"
    if not path.is_file():
        return
    try:
        baseline = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        st.warning("The archived checkpoint comparison could not be read.")
        return
    rows = []
    for name, run in records.items():
        historical = baseline.get("models", {}).get(name)
        same_protocol = run.get("protocol") == baseline.get("protocol") and run.get("seed") == baseline.get("seed")
        if not historical or not same_protocol:
            continue
        scores = run["test_metrics"]
        reference = historical["oil_test"]
        if scores.get("images") != reference.get("images"):
            continue
        for experiment, metrics, sources in [
            ("Published baseline", reference, historical["test_by_source"]),
            ("Full-data research run", scores, run["test_by_source"]),
        ]:
            rows.append({
                "Model": name, "Checkpoint set": experiment, "Oil-source images": metrics["images"],
                "IoU": metrics["iou"], "Dice": metrics["dice"], "Recall": metrics["recall"],
                "Precision": metrics["precision"],
                "Clean images with any predicted pixel": sources["clean_water"]["clean_image_fpr"],
            })
    if rows:
        st.subheader("Published and retrained checkpoints")
        st.write("The original and compact checkpoints below were re-scored on the same images "
                 "using the same oil labels and single-pass evaluation. Each checkpoint uses its own validation-selected threshold.")
        st.dataframe(rows, hide_index=True, width="stretch", column_config={
            "Clean images with any predicted pixel": st.column_config.NumberColumn(format="percent")
        })
        st.caption(baseline["limitation"])


def _evaluation_note(available):
    if _is_compact(available):
        st.caption("Full-data research run · compact models · thresholds chosen on validation data. "
                   "Pooled oil-source metrics include both radar datasets and drone imagery.")
        return
    st.info(
        "The archived runs used different training and evaluation protocols. "
        "Earlier five-class SAR masks also counted non-oil classes as foreground. "
        "Interpret those scores within their original experiment."
    )


def training_results(results, results_directory):
    page_heading("Training results", "Inspect the learning curves and held-out measurements for a recorded experiment.")
    available = _records(results)
    if not available:
        return
    _evaluation_note(available)
    model = st.selectbox("Experiment", list(available))
    record = available[model]
    st.caption(f"Protocol · {_protocol(record)}")
    fields = st.columns(3)
    validation = record.get("val_ious") or []
    fields[0].metric("Peak validation IoU", f"{max(validation):.3f}" if validation else "—")
    fields[1].metric("Selected epoch", record.get("best_epoch", "—"))
    threshold = record.get("best_threshold")
    fields[2].metric("Calibrated threshold", f"{threshold:.2f}" if threshold is not None else "—")

    inventory = record.get("training_data", {})
    if inventory.get("full_corpus"):
        with st.expander("Dataset partitions"):
            counts = []
            for source, label in SOURCE_LABELS.items():
                # Training and validation use the older "kaggle" key for the MKLab source.
                key = "kaggle" if source == "aerial" else source
                clean = source == "clean_water"
                counts.append({
                    "Source": label,
                    "Training": inventory["n_real_neg"] if clean else inventory["oil_train_sources"][key],
                    "Validation": inventory["clean_val"] if clean else inventory["oil_val_sources"][key],
                    "Test": inventory["test_source_counts"][source],
                })
            st.dataframe(counts, hide_index=True, width="stretch")
            st.caption("Counts reflect the splits used for this run after labelled pairs and repeated UAV image lineages were checked.")

    charts = st.columns(2)
    for col, title, series in [
        (charts[0], "Loss", {"Training": "train_losses", "Validation": "val_losses"}),
        (charts[1], "Validation overlap", {"IoU": "val_ious", "Dice": "val_dices"}),
    ]:
        with col:
            st.subheader(title)
            data = {label: pd.Series(record[key], dtype=float) for label, key in series.items() if record.get(key)}
            if data:
                frame = pd.DataFrame(data)
                frame.index += 1
                frame.index.name = "Epoch"
                st.line_chart(frame, x_label="Epoch", y_label=title, height=235)

    st.subheader("Held-out evaluation")
    test = record.get("test_metrics") or {}
    st.dataframe([{label: test[key] for key, label in METRICS.items() if key in test}],
                 hide_index=True, width="stretch")
    st.caption("IoU measures the overlap between predicted and labelled foreground. Recall measures how much labelled foreground was recovered.")
    _source_table(record)
    _scene_screening(record, results_directory)
    if record.get("profile") == "compact":
        return
    stem = model.replace(" ", "_").replace("+", "plus")
    samples = sorted(Path(results_directory).glob(f"{stem}_sample_*.png"))
    if samples:
        with st.expander("Archived prediction examples"):
            for col, path in zip(st.columns(len(samples)), samples):
                col.image(str(path), width="stretch")


def comparison(results, results_directory):
    page_heading("Model comparison", "Compare the recorded metrics and protocols for each architecture.")
    available = _records(results)
    if not available:
        return
    _evaluation_note(available)
    rows = []
    for name, record in available.items():
        metrics = record.get("test_metrics") or {}
        rows.append({"Model": name, "Protocol": _protocol(record),
                     **{label: metrics.get(key) for key, label in METRICS.items()},
                     "Parameters": record.get("num_parameters"),
                     "Training seconds": record.get("training_time")})
    data = pd.DataFrame(rows)
    st.subheader("Held-out metrics")
    st.dataframe(data, hide_index=True, width="stretch")
    metric = st.selectbox("Metric to plot", list(METRICS.values()))
    st.bar_chart(data, x="Model", y=metric, horizontal=True, color="#88E5CA")
    if _is_compact(available):
        _baseline_comparison(available, results_directory)
        selected = st.selectbox("Architecture for source breakdown", list(available))
        _source_table(available[selected])
        _scene_screening(available[selected], results_directory)
    st.subheader("Reading the scores")
    st.write("Precision measures how often a foreground prediction matches the annotation. "
             "Recall measures how much of the labelled foreground a model found. "
             "Accuracy also includes background pixels, which can dominate open-water scenes.")


def about(version):
    page_heading("About SpillScan", "Methods, limitations and citation information for the open-water segmentation workbench.")
    st.subheader("What the detector measures")
    st.write("The networks estimate the likelihood of an oil-like signature at each pixel. "
             "Coverage describes the fraction of this image inside the predicted region. "
             "Estimating a slick's area on the water requires georeferenced imagery, a scale and a separate calculation.")
    st.subheader("Interpreting a region of interest")
    st.write("Inspect the original scene alongside the overlay. Vessel wakes, land, shadows, "
             "low wind, glare and foam can resemble slicks. A region above the model threshold "
             "is a candidate for expert review. An empty mask can still miss a thin slick.")
    with st.expander("Input resolution and inference"):
        st.write("Each network receives three-channel 64 × 64 inputs. Augmented inference averages "
                 "flipped and rotated views. Tiled inference adds local detail. "
                 "The final overlay is drawn on the source image at display resolution.")
    with st.expander("Sensor coverage and training sources"):
        _dataset_table()
        st.write("Handheld photographs differ from satellite radar tiles and drone views. "
                 "Field performance needs independent, sensor-specific evaluation.")
    with st.expander("Session data and exports"):
        st.write("The detector processes uploaded imagery in memory. Up to 25 recent scan records "
                 "are kept in this browser session. An exported report may include capture time, "
                 "camera and location if supplied.")
    with st.expander("Software citation"):
        st.code(
            "@software{spillscan,\n"
            "  title = {SpillScan: Open-water oil-spill segmentation},\n"
            f"  version = {{{version}}},\n"
            "  url = {https://github.com/kostasppz/Oil-Spill-Detection-In-Open-Water}\n}",
            language="bibtex",
        )
