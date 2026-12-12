"""Training Studio controls, dataset preparation and candidate review."""

import copy
from datetime import datetime, timezone
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import tempfile

import streamlit as st
import torch

from model_store import MODEL_DIR, MODEL_FILES, MODEL_NAMES, RESULTS_DIR
from models import get_model, get_model_for_checkpoint
import retraining as rt
from . import workbench
from .checkpoints import active_candidate, available_models, get_runtime_model, using_compact_models


LOGGER = logging.getLogger("spillscan")


def _training_access_key():
    """Read the optional admin key without exposing secret lookup failures."""
    value = os.environ.get("SPILLSCAN_TRAINING_ACCESS_KEY", "")
    if value:
        return value
    try:
        return str(st.secrets.get("TRAINING_ACCESS_KEY", ""))
    except Exception:
        return ""


def _unlock_training():
    configured = _training_access_key()
    if not configured:
        st.info(
            "Retraining is installed but locked on this deployment. Add an admin "
            "key in Streamlit Community Cloud → App settings → Secrets."
        )
        st.code('TRAINING_ACCESS_KEY = "choose-a-long-private-key"', language="toml")
        st.caption(
            "The lock prevents visitors to a public app from consuming all CPU, "
            "memory and storage. Locally, set SPILLSCAN_TRAINING_ACCESS_KEY."
        )
        return False
    if st.session_state.get("_training_unlocked"):
        key_col, lock_col = st.columns([4, 1])
        with key_col:
            st.success("Training controls unlocked for this browser session.")
        with lock_col:
            if st.button("Lock", width="stretch", key="lock_training"):
                st.session_state["_training_unlocked"] = False
                st.rerun()
        return True
    entered = st.text_input(
        "Training administrator key",
        type="password",
        placeholder="Enter the private key",
    )
    if st.button("Unlock training", type="primary"):
        if hmac.compare_digest(entered, configured):
            st.session_state["_training_unlocked"] = True
            st.rerun()
        else:
            st.error("The administrator key is not correct.")
    return False


def _candidate_directory():
    path = st.session_state.get("_candidate_directory")
    if path and os.path.isdir(path):
        return path
    path = tempfile.mkdtemp(prefix="spillscan_candidates_")
    st.session_state["_candidate_directory"] = path
    return path


def _display_candidate(candidate):
    name = candidate["model_name"]
    metrics = candidate.get("best_metrics", {})
    active = active_candidate(name)
    showing_active = bool(active and active["sha256"] == candidate["sha256"])
    gate_passed = bool(candidate.get("quality_gate", {}).get("passed", False))
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Validation IoU", f"{metrics.get('iou', 0):.3f}")
        with c2:
            st.metric("Validation recall", f"{metrics.get('recall', 0):.3f}")
        with c3:
            st.metric("Validation precision", f"{metrics.get('precision', 0):.3f}")
        with c4:
            st.metric("Calibrated threshold", f"{candidate['best_threshold']:.2f}")
        st.caption(
            f"{name} · best epoch {candidate['best_epoch']} · "
            f"{candidate['duration_seconds'] / 60:.1f} min · "
            f"checkpoint `{candidate['sha256'][:12]}`"
        )
        if metrics.get("clean_image_fpr") is not None:
            st.caption(
                "Validation clean-image false-positive rate: "
                f"{metrics['clean_image_fpr'] * 100:.1f}%"
            )
        if candidate.get("test_metrics"):
            test = candidate["test_metrics"]
            st.caption(
                f"Held-out test IoU {test.get('iou', 0):.3f} · "
                f"recall {test.get('recall', 0):.3f} · "
                f"precision {test.get('precision', 0):.3f}"
            )

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download candidate checkpoint",
                key=f"download_weights_{candidate['sha256']}",
                data=Path(candidate["path"]).read_bytes(),
                file_name=Path(candidate["path"]).name,
                mime="application/octet-stream",
                width="stretch",
            )
        with d2:
            st.download_button(
                "Download run report",
                key=f"download_report_{candidate['sha256']}",
                data=candidate["report_json"],
                file_name=(
                    "spillscan_"
                    + name.replace("+", "plus").replace(" ", "_").lower()
                    + "_run.json"
                ),
                mime="application/json",
                width="stretch",
            )

        a1, a2 = st.columns(2)
        with a1:
            if st.button(
                "Active for this session" if showing_active else "Activate candidate for detection",
                disabled=showing_active or not gate_passed,
                type="primary",
                width="stretch",
                key=f"activate_{candidate['sha256']}",
            ):
                st.session_state.setdefault("_active_candidates", {})[name] = candidate
                st.session_state.pop("_pred_cache", None)
                st.session_state.pop("_pred_cache_cmp", None)
                st.rerun()
        if not gate_passed:
            st.caption(
                "Activation is disabled because the validation/test quality gate "
                "did not pass (or is absent in an older run report)."
            )
        with a2:
            if st.button(
                "Restore published checkpoint",
                disabled=not bool(active),
                width="stretch",
                key=f"restore_{candidate['sha256']}",
            ):
                st.session_state.get("_active_candidates", {}).pop(name, None)
                st.session_state.pop("_pred_cache", None)
                st.session_state.pop("_pred_cache_cmp", None)
                st.rerun()


def _show_adaptation_study():
    """Review candidates fitted on frozen published feature extractors."""
    reports = sorted((RESULTS_DIR / "adaptation").glob("*.json"))
    if not reports:
        return
    with st.expander("Fine-tuning the original networks"):
        st.write(
            "Each experiment trained the output layer on the full training split. "
            "The feature extractor stayed fixed. The validation score compares the "
            "adapted checkpoint with the starting checkpoint on the same images."
        )
        report_path = st.selectbox("Adaptation report", reports, format_func=lambda path: path.stem)
        record = json.loads(report_path.read_text(encoding="utf-8"))
        name = record["model"]
        path = MODEL_DIR / "adapted" / MODEL_FILES[name]
        baseline = record["baseline_validation_score"]
        adapted = record["calibrated_validation"]["selection_score"]
        st.caption(f"Original validation score {baseline:.3f} · adapted {adapted:.3f}")
        st.caption(record["limitation"])
        if using_compact_models():
            st.info("Select Published baseline in the sidebar to review or activate an original-network candidate.")
            return
        if not path.is_file():
            st.warning("The checkpoint file for this report is unavailable.")
            return
        _display_candidate({
            **record,
            "model_name": name,
            "checkpoint_set": "Published baseline",
            "best_epoch": record["epochs"],
            "duration_seconds": record["training_seconds"],
            "best_metrics": record["calibrated_validation"],
            "confirmation_threshold": record["best_threshold"],
            "quality_gate": rt.candidate_quality_gate(record["calibrated_validation"], record["test_metrics"]),
            "path": str(path),
            "sha256": record["checkpoint_sha256"],
            "report_json": report_path.read_text(encoding="utf-8"),
        })


def page_retrain():
    workbench.page_heading(
        "Training studio",
        "Fine-tune a checkpoint, calibrate its threshold on validation data and review the candidate for use in this session.",
    )

    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    d1, d2, d3 = st.columns(3)
    with d1:
        st.metric("Compute device", device_name)
    with d2:
        st.metric("Acceleration", "CUDA + AMP" if torch.cuda.is_available() else "CPU mode")
    with d3:
        st.metric("Published models", len(available_models()))

    _show_adaptation_study()
    family = st.session_state.get("checkpoint_set", "Published baseline")
    candidates = {name: run for name, run in st.session_state.get("_training_candidates", {}).items()
                  if run.get("checkpoint_set", "Published baseline") == family}
    if candidates:
        st.subheader("Latest candidate checkpoints")
        for candidate in candidates.values():
            if os.path.exists(candidate.get("path", "")):
                _display_candidate(candidate)

    st.subheader("Start a new run")
    if not _unlock_training():
        return

    with st.container(border=True):
        left, right = st.columns(2)
        with left:
            model_name = st.selectbox("Architecture", MODEL_NAMES)
            dataset_mode = st.selectbox(
                "Dataset",
                [
                    "Full balanced research corpus",
                    "Deep-SAR repository corpus",
                    "Upload labelled ZIP",
                ],
                help=(
                    "The full corpus combines two satellite radar sources, drone imagery and clean-water "
                    "controls. Public Kaggle datasets are downloaded on first use."
                ),
            )
            profile = st.radio(
                "Training profile",
                ["Community Cloud trial", "Thesis / GPU run"],
                horizontal=True,
            )
            warm_start = st.toggle(
                "Warm-start from the active checkpoint",
                value=True,
                help="Fine-tuning converges faster than starting from random weights.",
            )
        with right:
            if profile == "Community Cloud trial":
                epochs = st.slider("Epochs", 2, 5, 3)
                max_train = st.slider("Maximum training images", 128, 1024, 512, 128)
                target_size = 64
                batch_size = 8
                max_minutes = 10
                st.caption("64×64 · batch 8 · 10-minute safety limit")
            else:
                epochs = st.slider("Epochs", 5, 50, 20, 5)
                full_corpus = dataset_mode == "Full balanced research corpus" and st.checkbox(
                    "Use every eligible real training image", value=True
                )
                max_train = None if full_corpus else st.slider(
                    "Maximum training images", 500, 10000, 6000, 500
                )
                target_size = 64
                st.caption(
                    "64×64 native training tiles (matches the deployed architecture)"
                )
                batch_size = st.select_slider(
                    "Batch size", options=[2, 4, 8, 16, 32],
                    value=16 if torch.cuda.is_available() else 4,
                )
                max_minutes = st.slider("Maximum runtime (minutes)", 15, 180, 60, 15)
            learning_rate = st.select_slider(
                "Maximum learning rate",
                options=[1e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3],
                value=2e-4,
                format_func=lambda value: f"{value:.0e}",
            )

    uploaded_dataset = None
    if dataset_mode == "Upload labelled ZIP":
        uploaded_dataset = st.file_uploader(
            "Labelled dataset ZIP",
            type=["zip"],
            help=(
                "Required folders: images/train, masks/train, images/val and "
                "masks/val. An images/test + masks/test split is optional."
            ),
            key="training_dataset_zip",
        )
        st.caption(
            "Image and mask filenames must share the same relative name. Binary "
            "masks use zero for background and any non-zero value for oil."
        )

    start_training = st.button(
        "Start validated retraining",
        type="primary",
        width="stretch",
        disabled=(dataset_mode == "Upload labelled ZIP" and uploaded_dataset is None),
    )
    if not start_training:
        st.caption(
            "A candidate is never published automatically. Download and archive the "
            "checkpoint and run report before replacing a production model."
        )
        return

    progress = st.progress(0, text="Preparing datasets…")
    live_metrics = st.empty()
    chart = st.empty()
    try:
        dataset_summary = {"mode": dataset_mode}
        test_loader = None
        with st.status("Preparing validated dataset partitions…", expanded=True) as status:
            if dataset_mode == "Full balanced research corpus":
                status.write(
                    "Resolving the versioned Deep-SAR, Sentinel-1 benchmark, UAV and "
                    "clean-water datasets. The first run downloads and caches "
                    "the public source files."
                )
                from dataset import get_balanced_data_loaders
                from torch.utils.data import ConcatDataset, DataLoader

                balanced = get_balanced_data_loaders(
                    batch_size=batch_size,
                    target_size=target_size,
                    max_train=max_train,
                    neg_frac=0.50,
                    synth_frac=0.0 if max_train is None else 0.25,
                    num_workers=0,
                )
                validation_dataset = ConcatDataset(
                    [balanced["oil_val"].dataset, balanced["clean_val"].dataset]
                )
                validation_loader = DataLoader(
                    validation_dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=0,
                    pin_memory=torch.cuda.is_available(),
                )
                train_loader = balanced["train"]
                test_loader = DataLoader(
                    ConcatDataset([loader.dataset for loader in balanced["test_by_source"].values()]),
                    batch_size=batch_size, shuffle=False,
                )
                dataset_summary.update(balanced["info"])
            elif dataset_mode == "Deep-SAR repository corpus":
                status.write(
                    "Resolving the versioned public Deep-SAR SOS corpus. "
                    "The first run downloads approximately 1.3 GB."
                )
                from dataset import get_data_loaders

                train_loader, validation_loader, test_loader, split = get_data_loaders(
                    batch_size=batch_size,
                    target_size=target_size,
                    max_train=max_train,
                    max_val=min(500, max(50, max_train // 5)),
                )
                dataset_summary.update(split)
                dataset_summary["warning"] = (
                    "This corpus has few clean-water controls; use the full balanced "
                    "corpus for a production candidate."
                )
            else:
                payload = uploaded_dataset.getvalue()
                digest = hashlib.sha256(payload).hexdigest()
                upload_roots = st.session_state.setdefault(
                    "_uploaded_dataset_roots", {}
                )
                extract_root = upload_roots.get(digest)
                if not extract_root or not os.path.isdir(extract_root):
                    extract_root = tempfile.mkdtemp(
                        prefix=f"spillscan_dataset_{digest[:12]}_"
                    )
                    rt.extract_dataset_archive(payload, extract_root)
                    upload_roots[digest] = extract_root
                pairs = rt.discover_dataset_pairs(extract_root)
                audit = rt.audit_dataset(pairs)
                loaders = rt.build_uploaded_loaders(
                    pairs,
                    target_size=target_size,
                    batch_size=batch_size,
                    max_train=max_train,
                    workers=0,
                    audit=audit,
                )
                train_loader = loaders["train"]
                validation_loader = loaders["validation"]
                test_loader = loaders["test"]
                dataset_summary.update(vars(audit))
                if audit.validation_clean == 0:
                    dataset_summary["warning"] = (
                        "The validation split contains no clean-water images, so its "
                        "false-positive rate cannot be estimated."
                    )
            if len(train_loader.dataset) <= 0 or len(validation_loader.dataset) <= 0:
                raise ValueError(
                    "Dataset preflight failed: training and validation must not be empty."
                )
            status.write(
                "Dataset preflight passed: required sources are populated, "
                "labels are paired and positive oil masks are present."
            )
            preflight = dataset_summary.get("preflight", {})
            clipped_uav_polygons = sum(
                int(details.get("boundary_clipped_polygons", 0))
                for name, details in preflight.items()
                if name.startswith("uav_") and isinstance(details, dict)
            )
            if clipped_uav_polygons:
                status.write(
                    f"UAV label normalization: {clipped_uav_polygons:,} "
                    "crop-augmented polygons were geometrically clipped to "
                    "the visible image boundary."
                )
            status.write(f"Training batches: {len(train_loader):,}")
            status.write(f"Validation batches: {len(validation_loader):,}")
            if dataset_summary.get("warning"):
                status.warning(dataset_summary["warning"])
            status.update(label="Dataset ready", state="complete")

        source_model = get_runtime_model(model_name) if warm_start else None
        if warm_start and source_model is None:
            st.warning("The current checkpoint was unavailable. Starting from a new model.")
        torch.manual_seed(42)
        training_model = (
            copy.deepcopy(source_model) if source_model is not None
            else get_model(model_name, profile="compact" if using_compact_models() else "original")
        )

        config = rt.TrainingConfig(
            model_name=model_name,
            epochs=epochs,
            batch_size=batch_size,
            target_size=target_size,
            learning_rate=learning_rate,
            clean_penalty=0.80,
            patience=3 if profile == "Community Cloud trial" else 5,
            max_minutes=max_minutes,
            seed=42,
            use_amp=True,
        )
        epoch_rows = []

        def update_batch_progress(epoch, total_epochs, batch, total_batches, loss):
            # Dataset preparation occupies 0–10%, training 10–90%, and the
            # independent evaluation/save verification occupies 90–100%.
            completed = ((epoch - 1) + batch / max(1, total_batches)) / total_epochs
            progress.progress(
                0.10 + 0.80 * completed,
                text=(
                    f"Epoch {epoch}/{total_epochs} · batch {batch}/{total_batches} · "
                    f"running loss {loss:.4f}"
                ),
            )

        def update_progress(record, epoch, total):
            epoch_rows.append(record)
            progress.progress(
                0.10 + 0.80 * min(1.0, epoch / total),
                text=(
                    f"Epoch {epoch}/{total} · IoU {record['iou']:.3f} · "
                    f"recall {record['recall']:.3f} · threshold "
                    f"{record['threshold']:.2f}"
                ),
            )
            live_metrics.markdown(
                f"**Loss:** {record['train_loss']:.4f} &nbsp; · &nbsp; "
                f"**Dice:** {record['dice']:.3f} &nbsp; · &nbsp; "
                f"**Precision:** {record['precision']:.3f} &nbsp; · &nbsp; "
                f"**Recall:** {record['recall']:.3f}"
            )
            chart.line_chart(
                {
                    "Validation IoU": [row["iou"] for row in epoch_rows],
                    "Validation recall": [row["recall"] for row in epoch_rows],
                    "Validation precision": [row["precision"] for row in epoch_rows],
                },
                x_label="Epoch",
                y_label="Score",
            )

        result = rt.train_candidate(
            training_model,
            train_loader,
            validation_loader,
            config,
            progress_callback=update_progress,
            batch_progress_callback=update_batch_progress,
        )
        test_metrics = None
        if test_loader is not None and len(test_loader.dataset):
            test_metrics, _ = rt.evaluate_thresholds(
                result["model"],
                test_loader,
                torch.device("cpu"),
                thresholds=(result["best_threshold"],),
            )

        progress.progress(0.92, text="Evaluating and verifying the selected checkpoint…")
        checkpoint = rt.checkpoint_bytes(result["model"])
        candidate_path, candidate_sha = rt.write_candidate_checkpoint(
            checkpoint, Path(_candidate_directory()) / hashlib.sha256(checkpoint).hexdigest(), model_name
        )
        verified_model, verified_sha = rt.load_verified_checkpoint(
            candidate_path, None, candidate_sha,
            model_from_state=lambda state: get_model_for_checkpoint(model_name, state),
        )
        result["model"] = verified_model
        quality_gate = rt.candidate_quality_gate(result["best_metrics"], test_metrics)
        report = {key: value for key, value in result.items() if key != "model"}
        report["dataset"] = dataset_summary
        report["test_metrics"] = test_metrics
        report["checkpoint_sha256"] = candidate_sha
        report["checkpoint_reload_verified"] = verified_sha == candidate_sha
        report["quality_gate"] = quality_gate
        report["created_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        candidate = {
            **report,
            "checkpoint_set": st.session_state.get("checkpoint_set", "Published baseline"),
            "path": str(candidate_path),
            "sha256": candidate_sha,
            "report_json": json.dumps(report, indent=2),
        }
        st.session_state.setdefault("_training_candidates", {})[model_name] = candidate
        progress.progress(1.0, text="Checkpoint saved, reloaded and verified")
        if quality_gate["passed"]:
            st.success(
                "The candidate passed validation/test gates and strict checkpoint "
                "reload verification. It is ready for review and activation."
            )
        else:
            st.error(
                "The checkpoint was saved for analysis but failed the quality gate; "
                "it cannot be activated for detection."
            )
        _display_candidate(candidate)
    except Exception as exc:
        LOGGER.exception("Retraining workflow failed")
        progress.empty()
        st.error(
            "The retraining run stopped safely. The published model was not changed."
        )
        with st.expander("Training diagnostics"):
            st.code(f"{type(exc).__name__}: {exc}")
