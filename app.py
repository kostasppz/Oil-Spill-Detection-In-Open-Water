"""SpillScan image screening and Streamlit navigation."""

from datetime import datetime
import hashlib
import os
import time

from matplotlib import colormaps
import numpy as np
from PIL import Image
import streamlit as st
import torch

import detection as det
from image_input import MAX_UPLOAD_MB, ImageTooLargeError, preprocess_image
from interface import research, workbench
from interface.checkpoints import (
    active_candidate, available_models, checkpoint_description, get_best_model_name,
    get_runtime_model, load_results, runtime_signature, using_compact_models,
)
from interface.training import page_retrain
from interpretation import (
    UNRESOLVED_BOUNDARY, UNRESOLVED_CAPTION, localized_region_name,
    recommended_actions as _recommended_actions, status_presentation as _status_presentation,
)
from model_store import MODEL_DIR, MODEL_FILES, MODEL_NAMES, MODEL_REMOTE_GDRIVE, RESULTS_DIR, compact_available
from visual_report import overlay_image, region_caption, report_png


APP_VERSION = "2.2.1"
# Longest side (px) the annotated overlay is rendered at. The coarse model
# output is refined and drawn on this higher-resolution image so the highlight
# follows a smooth, edge-snapped boundary instead of a blocky 64px square.
DISPLAY_MAX = 768
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

META_DESCRIPTION = (
    "SpillScan is a research application for examining possible oil slicks "
    "in satellite radar, drone and field imagery with three semantic-segmentation "
    "architectures. Results require independent expert verification."
)

st.set_page_config(
    page_title="SpillScan — Oil Spill Segmentation Research",
    page_icon=":material/radar:",
    layout="wide",
    initial_sidebar_state="auto",
    menu_items={
        "About": META_DESCRIPTION,
        "Get help": None,
        "Report a bug": None,
    },
)


workbench.apply_theme()
workbench.set_page_metadata(META_DESCRIPTION)


def _rational_to_float(x):
    """Normalize EXIF rationals: PIL IFDRational, (num, den) tuple, int, or float."""
    if x is None:
        return None
    try:
        if isinstance(x, (tuple, list)) and len(x) == 2:
            num, den = x
            return float(num) / float(den) if float(den) != 0 else 0.0
        return float(x)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _decode_ref(ref):
    """EXIF refs may arrive as 'N'/'S'/'E'/'W' strings or b'N'-style bytes."""
    if ref is None:
        return ""
    if isinstance(ref, bytes):
        try: ref = ref.decode("ascii", errors="ignore")
        except Exception: return ""
    return str(ref).strip().upper()


def _dms_to_deg(dms, ref):
    """Convert EXIF GPS DMS (degrees, minutes, seconds) to signed decimal degrees.
    Handles rational tuples, IFDRational, ints/floats and bytes refs."""
    if dms is None:
        return None
    try:
        parts = [_rational_to_float(x) for x in dms]
        if len(parts) < 3 or any(p is None for p in parts[:3]):
            return None
        d, m, s = parts[0], parts[1], parts[2]
        deg = d + m / 60.0 + s / 3600.0
        if _decode_ref(ref) in ("S", "W"):
            deg = -deg
        return deg
    except (TypeError, ValueError):
        return None


def extract_image_metadata(uploaded_file):
    """Pull GPS coordinates, capture time and camera info from EXIF.
    Returns a dict (possibly empty). Safe on files without EXIF."""
    meta = {"lat": None, "lng": None, "taken_at": None, "camera": None, "altitude_m": None}
    try:
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        with Image.open(uploaded_file) as img:
            exif = getattr(img, "_getexif", lambda: None)()
        if not exif:
            return meta
        from PIL.ExifTags import TAGS, GPSTAGS
        tagged = {TAGS.get(k, k): v for k, v in exif.items()}
        meta["taken_at"] = tagged.get("DateTimeOriginal") or tagged.get("DateTime")
        make = tagged.get("Make"); model = tagged.get("Model")
        if make or model:
            meta["camera"] = " ".join(filter(None, [str(make).strip() if make else None,
                                                    str(model).strip() if model else None]))
        gps_info = tagged.get("GPSInfo")
        if gps_info:
            gps = {GPSTAGS.get(k, k): v for k, v in gps_info.items()}
            lat = _dms_to_deg(gps.get("GPSLatitude"), gps.get("GPSLatitudeRef"))
            lng = _dms_to_deg(gps.get("GPSLongitude"), gps.get("GPSLongitudeRef"))
            if lat is not None and lng is not None:
                meta["lat"], meta["lng"] = lat, lng
            alt = _rational_to_float(gps.get("GPSAltitude"))
            if alt is not None:
                # GPSAltitudeRef: 0 = above sea level, 1 = below sea level
                alt_ref = gps.get("GPSAltitudeRef")
                try:
                    if isinstance(alt_ref, bytes): alt_ref = alt_ref[0] if alt_ref else 0
                    if int(alt_ref or 0) == 1: alt = -alt
                except (TypeError, ValueError):
                    pass
                meta["altitude_m"] = alt
    except Exception:
        pass
    finally:
        if hasattr(uploaded_file, "seek"):
            try: uploaded_file.seek(0)
            except Exception: pass
    return meta


AUTHORITY_HOTLINES = [
    ("🇺🇸  United States",  "NOAA / US Coast Guard National Response Center", "1-800-424-8802", "https://nrc.uscg.mil/"),
    ("🇪🇺  European Union", "EMSA — European Maritime Safety Agency",         "+351 21 1209 200", "https://www.emsa.europa.eu/"),
    ("🇬🇧  United Kingdom", "MCA — Maritime & Coastguard Agency",              "999 (emergency)",  "https://www.gov.uk/government/organisations/maritime-and-coastguard-agency"),
    ("🇦🇺  Australia",      "AMSA — Australian Maritime Safety Authority",     "1800 641 792",     "https://www.amsa.gov.au/marine-environment/incident-response"),
    ("🇨🇦  Canada",         "Canadian Coast Guard — Marine Pollution",         "1-800-265-0237",   "https://www.ccg-gcc.gc.ca/"),
    ("🌍  Global",          "ITOPF — Int'l Tanker Owners Pollution Federation","+44 20 7566 6999", "https://www.itopf.org/"),
]


_CSV_INJECT_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _sanitize_csv_cell(value):
    """Neutralize spreadsheet formula injection in a CSV cell value.

    Spreadsheet applications (Excel, LibreOffice Calc, Google Sheets) treat
    cells that start with =, +, -, @, tab, or CR as formulas.  Prefixing such
    values with a single-quote tells them to treat the content as plain text,
    preventing attacker-controlled EXIF metadata from executing as a formula
    when an exported CSV is opened.
    """
    if not isinstance(value, str):
        return value
    if value.startswith(_CSV_INJECT_PREFIXES):
        return "'" + value
    return value


def record_scan(severity_label, oil_pct, model_name, meta, thumbnail_png_bytes=None,
                scan_key=None, checkpoints="", localization_method="pixel_threshold"):
    """Record a scan in the in-session history (capped at 25 most recent).

    `scan_key` identifies one logical analysis (same image/model/threshold). When
    provided, a rerun of the same analysis — e.g. after the user saves a location
    — updates the existing entry in place instead of appending a duplicate.
    """
    history = st.session_state.setdefault("scan_history", [])
    entry = {
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "severity": severity_label,
        "oil_pct": float(oil_pct) if oil_pct is not None else None,
        "localization_unresolved": localization_method == "unresolved",
        "localization_method": localization_method,
        "model": model_name,
        "checkpoints": checkpoints,
        "lat": meta.get("lat") if meta else None,
        "lng": meta.get("lng") if meta else None,
        "taken_at": meta.get("taken_at") if meta else None,
        "camera": meta.get("camera") if meta else None,
        "thumb": thumbnail_png_bytes,
        "scan_key": scan_key,
    }
    if scan_key is not None:
        for i, row in enumerate(history):
            if row.get("scan_key") == scan_key:
                entry["ts"] = row.get("ts", entry["ts"])  # keep original time
                history[i] = entry
                return
    history.insert(0, entry)
    st.session_state["scan_history"] = history[:25]


def _file_key(uploaded_file):
    """Stable, content-derived per-upload key for session-scoped state.

    Hashes the raw bytes (not just name+size) so two different images can never
    collide and reuse each other's cached inference or saved location. Restores
    the read pointer so downstream readers are unaffected.
    """
    name = getattr(uploaded_file, "name", "image")
    try:
        pos = uploaded_file.tell()
    except Exception:
        pos = None
    try:
        uploaded_file.seek(0)
        data = uploaded_file.read()
        digest = hashlib.sha1(data).hexdigest()[:16]
    except Exception:
        digest = str(getattr(uploaded_file, "size", 0))
    finally:
        try:
            uploaded_file.seek(pos if pos is not None else 0)
        except Exception:
            pass
    return f"{name}|{digest}"


def render_metadata_card(meta, uploaded_file):
    """Always-visible details card: location, capture time and camera.

    Reads what it can from EXIF, falls back to sensible values when EXIF is
    missing, and lets the user type or adjust the location by hand so it shows
    on the map and is saved with the scan.
    """
    if meta is None:
        meta = {}
    fkey = _file_key(uploaded_file)
    manual_store = st.session_state.setdefault("manual_loc", {})

    # Remember when this image was first seen, as a capture-time fallback.
    seen = st.session_state.setdefault("_file_seen", {})
    if fkey not in seen:
        seen[fkey] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    upload_time = seen[fkey]

    exif_gps = meta.get("lat") is not None and meta.get("lng") is not None
    saved = manual_store.get(fkey)
    # A saved manual location always wins (survives reruns and lets the user
    # correct/override EXIF GPS); otherwise fall back to EXIF.
    if saved:
        meta["lat"], meta["lng"] = saved["lat"], saved["lng"]
        meta["place"] = saved.get("place") or meta.get("place")
    has_gps = meta.get("lat") is not None and meta.get("lng") is not None
    loc_source = "Entered manually" if saved else ("EXIF GPS" if exif_gps else None)

    # Capture-time fallback so the field is never blank.
    if not meta.get("taken_at"):
        meta["taken_at"] = f"{upload_time} (upload time)"

    with st.expander("Image details and location"):
        c1, c2, c3 = st.columns(3)
        with c1:
            if has_gps:
                lat, lng = meta["lat"], meta["lng"]
                gmaps = f"https://www.google.com/maps?q={lat:.6f},{lng:.6f}"
                place = meta.get("place")
                place_line = f"{place}  \n" if place else ""
                st.markdown(
                    f"**Location**  \n{place_line}`{lat:.5f}, {lng:.5f}`  \n"
                    f"[Open in Maps ↗]({gmaps})"
                )
                st.caption(f"Source: {loc_source}")
            else:
                st.markdown("**Location**  \n*Add it below ↓*")
        with c2:
            st.markdown(f"**Captured**  \n{meta.get('taken_at')}")
            if meta.get("altitude_m") is not None:
                st.caption(f"Altitude: {meta['altitude_m']:.0f} m")
        with c3:
            st.markdown(f"**Camera**  \n{meta.get('camera') or 'Not available'}")

        # Manual coordinates are optional for image analysis.
        with st.expander(
            "✏️  Edit location" if has_gps else "📍  Add location for this photo",
            expanded=False,
        ):
            st.caption(
                "No GPS in the photo? Enter where it was taken (tip: copy "
                "coordinates from Google Maps) so it appears on the map and in "
                "your scan report."
            )
            with st.form(f"loc_form_{fkey}", clear_on_submit=False):
                fc1, fc2 = st.columns(2)
                with fc1:
                    in_lat = st.number_input(
                        "Latitude", value=float(meta["lat"]) if has_gps else 0.0,
                        min_value=-90.0, max_value=90.0, step=0.0001, format="%.6f",
                    )
                with fc2:
                    in_lng = st.number_input(
                        "Longitude", value=float(meta["lng"]) if has_gps else 0.0,
                        min_value=-180.0, max_value=180.0, step=0.0001, format="%.6f",
                    )
                in_place = st.text_input(
                    "Place or description (optional)",
                    value=meta.get("place", ""),
                    placeholder="e.g. Harbour entrance, Piraeus",
                )
                bc1, bc2 = st.columns([3, 1])
                with bc1:
                    submitted = st.form_submit_button(
                        "💾  Save location", type="primary", width="stretch",
                    )
                with bc2:
                    cleared = st.form_submit_button(
                        "Clear", width="stretch",
                    )
            if submitted:
                manual_store[fkey] = {
                    "lat": float(in_lat), "lng": float(in_lng),
                    "place": in_place.strip(),
                }
                st.rerun()
            if cleared:
                manual_store.pop(fkey, None)
                meta["lat"] = meta["lng"] = None
                meta.pop("place", None)
                st.rerun()

        if has_gps:
            try:
                import pandas as pd
                st.map(pd.DataFrame([{"lat": meta["lat"], "lon": meta["lng"]}]),
                       latitude="lat", longitude="lon", size=200, zoom=10)
            except Exception:
                pass


def render_authority_panel(severity_label):
    """Quick links to oil-spill reporting authorities. Shown when oil is detected."""
    if severity_label == "CLEAN":
        return
    with st.container(border=True):
        st.markdown("#### Environmental reporting contacts")
        st.caption(
            "If this looks like a real spill, report it immediately. "
            "Authorities can dispatch responders, satellites and clean-up crews. "
            "SpillScan is a research preview — your report may support a faster response."
        )
        cols = st.columns(2)
        for i, (region, name, phone, url) in enumerate(AUTHORITY_HOTLINES):
            with cols[i % 2]:
                st.markdown(
                    f"""<div style="background:#161B28; border:1px solid #2A3142;
                                    border-radius:10px; padding:.7rem .9rem; margin-bottom:.5rem;">
                        <div style="font-size:.85rem; color:#8A94A6;">{region}</div>
                        <div style="font-weight:600; color:#E8EAF0;">{name}</div>
                        <div style="color:#00D4AA; font-family:monospace; margin-top:2px;">{phone}</div>
                        <a href="{url}" target="_blank" style="color:#7AB8FF; font-size:.85rem;">Open site ↗</a>
                    </div>""",
                    unsafe_allow_html=True,
                )


def _build_text_report(info, meta, model_label, severity, accuracy_mode, threshold,
                       status="confirmed_oil", reason=None, max_prob=None, checkpoints=""):
    """Assemble a plain-text incident report for download."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    L = []
    L.append("SPILLSCAN — OIL SPILL DETECTION REPORT")
    L.append("=" * 52)
    L.append(f"Generated       : {ts}")
    L.append(f"Model           : {model_label}")
    L.append(f"Checkpoints     : {checkpoints}")
    L.append(f"Detection mode  : {accuracy_mode}")
    L.append(f"Sensitivity     : {threshold:.2f}")
    L.append("")
    extent = localized_region_name(info.get("localization_method"))
    L.append("RESULT")
    L.append("-" * 52)
    if status != "confirmed_oil":
        L.append(f"Status               : {severity}  (NOT a confirmed oil detection)")
        if reason:
            L.append(f"Explanation          : {reason}")
        L.append("")
        L.append("Diagnostic figures (unverified — do not treat as an oil measurement):")
        peak = max_prob if max_prob is not None else info['max_confidence']
        L.append(f"  Peak model confidence  : {peak:.3f}")
        if info.get("localization_unresolved"):
            L.append(f"  Region boundary        : {UNRESOLVED_BOUNDARY}")
            L.append("  Predicted coverage     : Unavailable")
        else:
            L.append(f"  {extent or 'Candidate signal area':<21}: {info['coverage_pct']:.2f}% of frame")
        L.append("")
    else:
        L.append(f"Predicted extent     : {severity}")
        L.append(f"{extent or 'Predicted coverage':<21}: {info['coverage_pct']:.2f}% of frame")
        if extent and reason:
            L.append(f"Boundary selection   : {reason}")
        L.append(f"Candidate regions    : {info['n_slicks']}")
        L.append(f"Largest region       : {info['largest_pct']:.2f}% of frame")
        L.append(f"Mean confidence      : {info['mean_confidence']:.3f}")
        L.append(f"Peak confidence      : {info['max_confidence']:.3f}")
        L.append(f"Boundary uncertainty : {info['uncertain_frac']*100:.1f}% of detected pixels")
        if info.get("mean_agreement") is not None:
            L.append(f"Model agreement      : {info['mean_agreement']*100:.1f}%")
        L.append(f"Fragmentation        : {info['fragmentation']:.2f} (0 = single slick)")
        L.append("")
        if info["slicks"]:
            L.append("PER-SLICK BREAKDOWN")
            L.append("-" * 52)
            for i, s in enumerate(info["slicks"][:10], start=1):
                loc = det.location_word(*s["centroid_rel"])
                L.append(f"  #{i:<2d} {s['area_pct']:>6.2f}% of frame | {s['area_px']:>8,d} px | "
                         f"{loc:<13} | conf {s['confidence']:.2f}")
            L.append("")
    L.append("CAPTURE DETAILS")
    L.append("-" * 52)
    if meta:
        if meta.get("taken_at"):
            L.append(f"Captured        : {meta['taken_at']}")
        if meta.get("camera"):
            L.append(f"Camera          : {meta['camera']}")
        if meta.get("place"):
            L.append(f"Place           : {meta['place']}")
        if meta.get("lat") is not None and meta.get("lng") is not None:
            L.append(f"Coordinates     : {meta['lat']:.5f}, {meta['lng']:.5f}")
        if meta.get("altitude_m") is not None:
            L.append(f"Altitude        : {meta['altitude_m']:.0f} m")
    L.append("")
    L.append("ACTIONS")
    L.append("-" * 52)
    for a in _recommended_actions(severity):
        L.append(f"  - {a}")
    L.append("")
    L.append("Research preview. Model segmentation supports screening but is not a")
    L.append("substitute for official verification. Sizes are relative to the image")
    L.append("frame, not calibrated ground measurements.")
    return "\n".join(L)


def _render_overlay(display_rgb, mask, info, model_label, status, checkpoints):
    """Display aligned photo/ROI views and return their labelled PNG export."""
    overlay = overlay_image(display_rgb, mask, info["slicks"], status)
    caption = region_caption(status, info["coverage_pct"],
                             localization_unresolved=info.get("localization_unresolved", False),
                             localization_method=info.get("localization_method"))
    original_column, region_column = st.columns(2)
    original_column.image(display_rgb, caption="Original image", output_format="PNG", width="stretch")
    region_column.image(overlay, caption=f"Region of interest · {caption}",
                        output_format="PNG", width="stretch")
    st.caption(f"{model_label} · {checkpoints}")
    return report_png(display_rgb, overlay, model_label, caption, checkpoints)


def _boundary_retry(model_name, record, image_key, display_rgb):
    """Provide the validated DeepLab tile check, computed only for unresolved cores."""
    if model_name != "DeepLabV3+" or record.get("profile") != "compact" or not record.get("screening"):
        return None

    def aligned_tiles():
        key = (image_key, runtime_signature(model_name))
        cache = st.session_state.get("_boundary_tiles", {})
        if cache.get("key") != key:
            model = get_runtime_model(model_name)
            if model is None:
                return None
            try:
                scores = det.predict_tiled(model, display_rgb, analysis_max=192, tta_level="standard")
            except (RuntimeError, ValueError):
                st.warning("The overlapping-tile boundary check could not run for this image.")
                return None
            cache = {"key": key, "scores": scores}
            st.session_state["_boundary_tiles"] = cache
        return det.refine_probability(cache["scores"], display_rgb)

    return aligned_tiles


def page_predict():
    workbench.page_heading(
        "Open-water analysis",
        "Locate possible oil slicks in satellite radar, drone imagery and water-surface photographs.",
        photograph=True,
    )
    results = load_results() or {}
    models_available = available_models()
    if not models_available:
        st.error("No model checkpoints are available. Add a trained checkpoint to saved_models to enable analysis.")
        return

    with st.container(border=True):
        uploaded_file = workbench.choose_image(MAX_UPLOAD_MB)
    default_model = get_best_model_name(results, models_available)
    with st.expander("Analysis settings"):
        left, right = st.columns(2)
        with left:
            selected_model = st.selectbox(
                "Segmentation model", models_available,
                index=models_available.index(default_model),
                help="Among bundled models that meet the 5% validation scene false-alert target, the default favours "
                     "the highest scene sensitivity. Validation IoU breaks ties and guides selection when scene calibration is unavailable.",
            )
            selected_candidate = active_candidate(selected_model)
            if selected_candidate:
                st.caption("Using the training candidate activated for this session.")
            elif not using_compact_models() and not (MODEL_DIR / MODEL_FILES[selected_model]).is_file():
                st.caption("The first run downloads this checkpoint.")
            compare_all = st.toggle(
                "Compare available models", help="Run each model separately and inspect its predicted region."
            )
        with right:
            modes = {
                "High (8× TTA)": "Average eight views",
                "Detailed (overlapping tiles)": "Inspect overlapping tiles",
                "Maximum (3-model ensemble)": "Combine model predictions",
                "Standard (fast)": "Single pass",
            }
            accuracy_mode = st.selectbox(
                "Inference method", list(modes), format_func=modes.get, disabled=compare_all,
                help="Augmented views average flips and rotations. Tiles preserve local detail. The ensemble combines the available networks.",
            )
            if compare_all:
                accuracy_mode = "High (8× TTA)"
                st.caption("Each model uses eight augmented views.")
            model_settings = selected_candidate or results.get(selected_model, {})
            default_threshold = float(model_settings.get("best_threshold", 0.65))
            threshold = st.slider(
                "Pixel threshold", 0.30, 0.90, min(0.90, max(0.30, default_threshold)), 0.01,
                key=f"threshold_{selected_model}_{runtime_signature(selected_model)}",
                help="Higher thresholds select fewer pixels. A separate scene-level check determines whether a region is reported.",
            )
            screening = model_settings.get("screening")
            if screening and not compare_all and accuracy_mode in ("High (8× TTA)", "Detailed (overlapping tiles)"):
                st.caption(
                    f"Scene confirmation threshold · {screening['confirmation_threshold']:.2f}. "
                    "This separate cutoff applies to a connected region in the whole-scene prediction."
                )
            elif screening and not compare_all:
                st.caption("The reported scene sensitivity and false-alert rates apply to the eight-view detector.")
    if uploaded_file is None:
        st.caption("For a field scan, aim down at open water and avoid strong reflections. "
                   "Choose Examples to try a radar tile or a clean-water photograph.")
        return

    meta = extract_image_metadata(uploaded_file)
    try:
        original_image, image_tensor = preprocess_image(uploaded_file)
    except ImageTooLargeError as e:
        st.error(str(e))
        return
    except Exception as e:
        st.error("This file could not be read as an image. "
                 "Please try a PNG, JPG, TIFF, BMP or WebP file.")
        with st.expander("Details for troubleshooting"):
            st.code(f"{type(e).__name__}: {e}")
        return

    render_metadata_card(meta, uploaded_file)

    _INFERENCE_COOLDOWN = 5
    fkey = _file_key(uploaded_file)

    def wait_for_inference_slot():
        """Finish a queued scan after the cooldown, even without another UI interaction."""
        elapsed = time.time() - st.session_state.get("_last_inference_ts", 0.0)
        remaining = min(_INFERENCE_COOLDOWN, _INFERENCE_COOLDOWN - elapsed)
        if remaining > 0:
            with st.spinner("Preparing next scan…"):
                time.sleep(remaining)

    # Display-resolution canvas the refinement + overlay are computed on, so the
    # highlight traces the real spill edge instead of a blocky 64px square.
    disp_img = original_image.copy()
    disp_img.thumbnail((DISPLAY_MAX, DISPLAY_MAX), Image.Resampling.BILINEAR)
    disp_arr = np.asarray(disp_img.convert("RGB"))

    quality = det.assess_image_quality(disp_arr)
    with st.container(border=True):
        q1, q2 = st.columns([1, 4])
        with q1:
            st.metric("Capture quality", f"{quality['score']:.0f}/100")
            st.caption(quality["grade"])
        with q2:
            if quality["warnings"]:
                st.markdown("**Image-quality checks**")
                for warning in quality["warnings"]:
                    st.caption(f"• {warning}")
            else:
                st.markdown("**Image-quality checks passed**")
                st.caption("Contrast, sharpness, exposure and resolution are suitable for screening.")

    _MODE_MAP = {
        "Standard (fast)": ("off", False, False),
        "High (8× TTA)": ("high", False, False),
        "Detailed (overlapping tiles)": ("standard", False, True),
        "Maximum (3-model ensemble)": ("high", True, False),
    }
    tta_level, use_ensemble, use_tiles = _MODE_MAP.get(
        accuracy_mode, ("high", False, False)
    )

    if not compare_all:
        model_label = "Ensemble · 3 models" if use_ensemble else selected_model
        used_models = MODEL_NAMES if use_ensemble else [selected_model]
        checkpoints = checkpoint_description(used_models)
        runtime_key = tuple((name, runtime_signature(name)) for name in used_models)
        ckey = (fkey, checkpoints, runtime_key, accuracy_mode)
        cache = st.session_state.get("_pred_cache")
        if cache and cache.get("key") == ckey:
            prob_small = cache["prob"]
            gate_prob = cache.get("gate", prob_small)
            agree_small = cache["agree"]
            inference_ms = cache["ms"]
        else:
            wait_for_inference_slot()
            with st.spinner("Analyzing image…"):
                try:
                    t0 = time.time()
                    if use_ensemble:
                        ensemble = {name: get_runtime_model(name) for name in MODEL_NAMES}
                        missing = [name for name, model in ensemble.items() if model is None]
                        if missing:
                            st.error(f"Ensemble unavailable. Could not load {', '.join(missing)}. "
                                     "Select High or Standard mode to scan with an available model.")
                            return
                        models = list(ensemble.values())
                        prob_small, agree_small = det.predict_ensemble(
                            models, image_tensor, tta_level=tta_level)
                        gate_prob = prob_small
                    else:
                        model = get_runtime_model(selected_model)
                        if model is None:
                            if selected_model in MODEL_REMOTE_GDRIVE and not using_compact_models():
                                st.error(f"Could not load model weights for: {selected_model}. "
                                         f"These weights are downloaded from Google Drive on first "
                                         f"use — check the network connection and try again.")
                            else:
                                st.error(f"Could not load model weights for: {selected_model}. "
                                         f"Make sure `saved_models/{MODEL_FILES[selected_model]}` exists.")
                            return
                        if use_tiles:
                            prob_small = det.predict_tiled(
                                model,
                                disp_arr,
                                analysis_max=192,
                                tta_level=tta_level,
                                batch_size=16,
                            )
                            # Tiled crops preserve local boundaries, but legacy
                            # checkpoints can be overconfident without whole-scene
                            # context. Confirmation therefore remains gated by an
                            # independent global 8-way prediction.
                            gate_prob = det.predict_prob(
                                model, image_tensor, tta_level="high"
                            )
                        else:
                            prob_small = det.predict_prob(
                                model, image_tensor, tta_level=tta_level
                            )
                            gate_prob = prob_small
                        agree_small = None
                    inference_ms = (time.time() - t0) * 1000
                except Exception as e:
                    st.error("The model failed to process this image. Try a different image or a smaller file.")
                    with st.expander("Details for troubleshooting"):
                        st.code(f"{type(e).__name__}: {e}")
                    return
            st.session_state["_last_inference_ts"] = time.time()
            st.session_state["_pred_cache"] = {
                "key": ckey, "prob": prob_small, "gate": gate_prob,
                "agree": agree_small, "ms": inference_ms,
            }

        # Refine the coarse map up to display resolution, then decide honestly.
        # The decision uses the model-native prob_small for its confidence gates
        # and prob_full only for the overlay/area — so a weak, ambiguous signal
        # on clean water can never be reported as a confident oil spill.
        prob_full = det.refine_probability(prob_small, disp_arr)
        agree_full = (det.refine_probability(agree_small, disp_arr, use_guided=False)
                      if agree_small is not None else None)
        model_record = selected_candidate or results.get(selected_model, {})
        confirmation_threshold = None if use_ensemble else model_record.get("confirmation_threshold")
        if not use_ensemble and (tta_level == "high" or use_tiles):
            confirmation_threshold = model_record.get("screening", {}).get(
                "confirmation_threshold", confirmation_threshold
            )
        decision = det.decide_detection(
            gate_prob,
            prob_full,
            threshold,
            agreement=agree_full,
            confirmation_threshold=confirmation_threshold,
            tiled_probability=(
                _boundary_retry(selected_model, model_record, fkey, disp_arr)
                if tta_level == "high" and not use_ensemble and not use_tiles else None
            ),
        )
        status = decision["status"]
        mask_bool = decision["mask"]
        info = decision["info"]

        unresolved = decision.get("localization_unresolved", False)
        method = decision.get("localization_method", "unresolved" if unresolved else "pixel_threshold")
        extent_label = localized_region_name(method) or "Predicted coverage"
        oil_percentage = None if unresolved else info["coverage_pct"]
        max_conf = info["max_confidence"]
        confirmed = status == det.CONFIRMED_OIL
        sev_label, sev_color, sev_class, sev_desc, _ = \
            _status_presentation(status, oil_percentage, localization_unresolved=unresolved, localization_method=method)

        if confirmed:
            st.markdown(
                f"""<div class="{sev_class}">
                <div style="display:flex; align-items:center; justify-content:space-between;
                            flex-wrap:wrap; gap:1rem;">
                    <div>
                        <div style="font-size:.78rem; letter-spacing:.1em; opacity:.75;">PREDICTED EXTENT</div>
                        <div style="font-size:1.6rem; font-weight:700; color:{sev_color};">{sev_label}</div>
                        <div style="margin-top:6px;">{sev_desc}</div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-size:.78rem; letter-spacing:.1em; opacity:.75;">{extent_label.upper()}</div>
                        <div style="font-size:2rem; font-weight:700;">{oil_percentage:.1f}%</div>
                        <div style="font-size:.85rem; opacity:.8;">Max confidence {max_conf:.2f}</div>
                    </div>
                </div>
                </div>""",
                unsafe_allow_html=True,
            )
        else:
            # No confident detection: show the honest status, NOT a severity
            # rating or an "oil coverage" figure that would alarm falsely.
            st.markdown(
                f"""<div class="{sev_class}">
                    <div style="font-size:.78rem; letter-spacing:.1em; opacity:.75;">RESULT</div>
                    <div style="font-size:1.6rem; font-weight:700; color:{sev_color};">{sev_label}</div>
                    <div style="margin-top:6px;">{sev_desc}</div>
                    <div style="margin-top:8px; font-size:.9rem; opacity:.85;">{decision['reason']}</div>
                </div>""",
                unsafe_allow_html=True,
            )

        st.markdown("### Visual analysis")
        report_bytes = _render_overlay(disp_arr, mask_bool, info, model_label,
                                       status=status, checkpoints=checkpoints)

        # Incident summary. For a confirmed detection these are oil measurements;
        # otherwise they are clearly framed as unverified diagnostics.
        if confirmed:
            m1, m2, m3, m4 = st.columns(4)
            with m1: st.metric(extent_label, f"{info['coverage_pct']:.1f}%")
            with m2: st.metric("Candidate regions", f"{info['n_slicks']}")
            with m3: st.metric("Largest region", f"{info['largest_pct']:.1f}%")
            with m4: st.metric("Mean confidence", f"{info['mean_confidence']:.2f}")

            m5, m6, m7, m8 = st.columns(4)
            with m5: st.metric("Boundary uncertainty",
                               f"{info['uncertain_frac']*100:.0f}%",
                               help="Share of detected pixels the model is unsure about "
                                    "(probability near the decision threshold).")
            with m6: st.metric("Fragmentation", f"{info['fragmentation']:.2f}",
                               help="0 = one clean slick; higher = broken into many patches.")
            with m7:
                if info["mean_agreement"] is not None:
                    st.metric("Model agreement", f"{info['mean_agreement']*100:.0f}%",
                              help="How strongly the 3 models agree on the detected area.")
                else:
                    st.metric("Peak confidence", f"{info['max_confidence']:.2f}")
            with m8: st.metric("Inference", f"{inference_ms:.0f} ms")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Peak model confidence", f"{decision['max_prob']:.2f}",
                      help="Highest probability the model assigned to any pixel.")
            if unresolved:
                m2.metric("Predicted coverage", "Unavailable", help=UNRESOLVED_BOUNDARY)
            elif localized_region_name(method):
                m2.metric(extent_label, f"{info['coverage_pct']:.1f}%")
            else:
                m2.metric("Candidate signal area", f"{decision['candidate_cov']:.0%}",
                          help="Fraction of the frame showing an unverified signal.")
            with m3: st.metric("Inference", f"{inference_ms:.0f} ms")
            st.caption("These figures are diagnostic only — there is no confirmed oil "
                       "detection in this image.")

        if confirmed:
            with st.expander(f"📋 Per-slick breakdown ({info['n_slicks']} detected)",
                             expanded=info["n_slicks"] <= 4):
                rows = ["| # | Size (% frame) | Pixels | Location | Confidence |",
                        "|---|---|---|---|---|"]
                for i, s in enumerate(info["slicks"][:10], start=1):
                    loc = det.location_word(*s["centroid_rel"])
                    rows.append(f"| {i} | {s['area_pct']:.2f}% | {s['area_px']:,} | "
                                f"{loc} | {s['confidence']:.2f} |")
                st.markdown("\n".join(rows))
                st.caption("Sizes are relative to the image frame. Real-world area would "
                           "need camera altitude / ground-sample-distance calibration.")

        with st.container(border=True):
            st.markdown(f"#### 🧭 Recommended actions · {sev_label}")
            for action in _recommended_actions(sev_label):
                st.markdown(f"- {action}")
            st.caption("Research preview — model segmentation assists, it does not replace "
                       "official verification by trained responders.")

        with st.expander("Detailed maps"):
            probability_column, mask_column = st.columns(2)
            heatmap = colormaps["inferno"](prob_full, bytes=True)[..., :3]
            probability_column.image(
                heatmap, caption="Oil probability · dark 0 to pale yellow 1",
                output_format="PNG", width="stretch",
            )
            if unresolved:
                mask_column.caption(UNRESOLVED_CAPTION)
            else:
                mask_column.image(
                    mask_bool.astype(np.uint8) * 255, caption="Region mask · white pixels are selected",
                    output_format="PNG", width="stretch",
                )

        report_txt = _build_text_report(info, meta, model_label, sev_label,
                                        accuracy_mode, threshold,
                                        status=status, reason=decision["reason"],
                                        max_prob=decision["max_prob"], checkpoints=checkpoints)
        fname_tag = sev_label.lower().replace(" ", "_")
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "📥  Download report (PNG)", data=report_bytes,
                file_name=f"spillscan_{model_label.replace(' ','_').replace('·','')}_{fname_tag}.png",
                mime="image/png", type="primary", width="stretch", on_click="ignore",
            )
        with d2:
            st.download_button(
                "📄  Download report (text)", data=report_txt,
                file_name=f"spillscan_{fname_tag}_report.txt",
                mime="text/plain", width="stretch", on_click="ignore",
            )

        # Only surface the "report this spill" hotlines for a CONFIRMED detection.
        if confirmed:
            render_authority_panel(sev_label)
        record_scan(sev_label, oil_percentage if confirmed else None,
                    model_label, meta, report_bytes,
                    scan_key=(ckey, round(float(threshold), 3)), checkpoints=checkpoints,
                    localization_method=method)

    else:
        st.markdown("### Side-by-side model comparison")

        # Cache raw probabilities per (image, models) so reruns (saving a
        # location, changing the threshold) don't re-run every model again.
        ckey = (
            fkey, checkpoint_description(models_available),
            tuple((name, runtime_signature(name)) for name in models_available),
        )
        cache = st.session_state.get("_pred_cache_cmp")
        if cache and cache.get("key") == ckey:
            raw_probs = cache["raw"]
            failed_models = cache["failed"]
        else:
            wait_for_inference_slot()
            raw_probs = {}
            failed_models = []
            with st.spinner("Running all models…"):
                for name in models_available:
                    m = get_runtime_model(name)
                    if m is None:
                        failed_models.append(name)
                        continue
                    try:
                        raw_probs[name] = det.predict_prob(m, image_tensor, tta_level="high")
                    except Exception:
                        failed_models.append(name)
                        continue
            st.session_state["_last_inference_ts"] = time.time()
            st.session_state["_pred_cache_cmp"] = {
                "key": ckey, "raw": raw_probs, "failed": failed_models,
            }

        all_predictions = {}
        for name, prob in raw_probs.items():
            # Refine to display resolution, then run the SAME honest decision the
            # single-model view uses, so each model can only report a confirmed
            # detection when its own probabilities are decisively confident.
            prob_full = det.refine_probability(prob, disp_arr)
            active = active_candidate(name)
            model_record = active or results.get(name, {})
            decision = det.decide_detection(
                prob,
                prob_full,
                threshold,
                confirmation_threshold=model_record.get("screening", {}).get(
                    "confirmation_threshold", model_record.get("confirmation_threshold")
                ),
                tiled_probability=_boundary_retry(name, model_record, fkey, disp_arr),
            )
            status = decision["status"]
            confirmed = status == det.CONFIRMED_OIL
            unresolved = decision.get("localization_unresolved", False)
            method = decision.get("localization_method", "unresolved" if unresolved else "pixel_threshold")
            pct = None if unresolved else decision["info"]["coverage_pct"]
            label, color, css, _, _ = _status_presentation(status, pct, localization_unresolved=unresolved, localization_method=method)
            caption = region_caption(status, pct, localization_unresolved=unresolved, localization_method=method)
            all_predictions[name] = {
                'prob_full': prob_full, 'clean': decision["mask"], 'pct': pct,
                'slicks': decision["info"]["slicks"],
                'status': status, 'confirmed': confirmed,
                'label': label, 'color': color, 'css': css,
                'method': method, 'caption': caption,
            }

        if failed_models:
            st.warning(f"Skipped: {', '.join(failed_models)} (model unavailable or failed on this image).")

        if not all_predictions:
            st.error("No model weights could be loaded. Please run training first.")
            return

        checkpoints = checkpoint_description(all_predictions)
        st.caption(checkpoints)
        cols = st.columns(len(all_predictions))
        for i, (name, p) in enumerate(all_predictions.items()):
            with cols[i]:
                # Show a real coverage % only for a confirmed detection.
                readout = f"{p['pct']:.1f}% oil" if p["confirmed"] else "unverified"
                if p["method"] == "unresolved" or localized_region_name(p["method"]):
                    readout = p["caption"]
                st.markdown(
                    f"""<div class="{p['css']}" style="text-align:center;">
                    <div style="font-size:.75rem; opacity:.7;">{name}</div>
                    <div style="font-size:1.2rem; font-weight:700; color:{p['color']};">{p['label']}</div>
                    <div style="font-size:1.05rem; font-weight:700;">{readout}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

        # Use the same image-space renderer as the single-model view.
        st.image(disp_arr, caption="Original image", width="content")
        for (name, prediction), column in zip(all_predictions.items(), st.columns(len(all_predictions))):
            overlay = overlay_image(disp_arr, prediction["clean"], prediction["slicks"],
                                    prediction["status"])
            column.image(overlay, caption=f"{name} · {prediction['caption']}", output_format="PNG", width="stretch")
            heatmap = colormaps["inferno"](prediction["prob_full"], bytes=True)[..., :3]
            column.image(heatmap, caption=f"{name} · Oil probability (dark 0, bright 1)", width="stretch")

        # Keep a labelled report from the highest-severity model in history.
        report_model, report_prediction = max(
            all_predictions.items(),
            key=lambda item: (item[1]["confirmed"], item[1]["status"] == det.INCONCLUSIVE,
                              item[1]["pct"] if item[1]["pct"] is not None else -1),
        )
        report_overlay = overlay_image(disp_arr, report_prediction["clean"],
                                       report_prediction["slicks"], report_prediction["status"])
        report_bytes = report_png(disp_arr, report_overlay, report_model,
                                  report_prediction["caption"], checkpoints)
        compare_label = f"Compare ({len(all_predictions)} models)"
        if report_prediction["confirmed"]:
            render_authority_panel(report_prediction["label"])
        else:
            st.info(f"Comparison result · {report_prediction['caption']}")
        record_scan(
            report_prediction["label"],
            report_prediction["pct"] if report_prediction["confirmed"] else None,
            compare_label, meta, report_bytes,
            scan_key=("compare", ckey, tuple(all_predictions), round(float(threshold), 3)),
            checkpoints=checkpoints, localization_method=report_prediction["method"],
        )


def page_history():
    workbench.page_heading(
        "Scan history", "Review the last 25 analyses in this session and export their measurements.",
    )
    history = st.session_state.get("scan_history", [])
    if not history:
        st.info("Your first analysis will appear here.")
        workbench.navigate_button("Open detector", "Detect Oil Spill", type="primary")
        return

    geo = [h for h in history if h.get("lat") is not None and h.get("lng") is not None]
    if geo:
        try:
            import pandas as pd
            st.subheader("Scan locations")
            df = pd.DataFrame([{"lat": h["lat"], "lon": h["lng"]} for h in geo])
            st.map(df, latitude="lat", longitude="lon", size=300, zoom=2)
        except Exception:
            pass

    st.subheader(f"Recent scans · {len(history)}")
    c1, c2 = st.columns([3, 1])
    with c2:
        if st.button("Clear history", width="stretch"):
            st.session_state["scan_history"] = []
            st.rerun()

    previews = [row for row in history if row.get("thumb")]
    if previews:
        selected = st.selectbox(
            "Preview a scan", range(len(previews)),
            format_func=lambda i: f"{previews[i]['ts']} · {previews[i]['model']} · {previews[i]['severity']}",
        )
        saved_caption = (f"Saved visual report · {UNRESOLVED_CAPTION}"
                         if previews[selected].get("localization_unresolved") else "Saved visual report")
        st.image(previews[selected]["thumb"], caption=saved_caption, output_format="PNG", width="stretch")

    try:
        import pandas as pd
        df = pd.DataFrame([{
            "When": h["ts"],
            "Severity": h["severity"],
            "Region": UNRESOLVED_CAPTION if h.get("localization_unresolved") else localized_region_name(h.get("localization_method")),
            "Predicted oil (%)": round(h["oil_pct"], 2) if h.get("oil_pct") is not None and h["severity"] in {"LOW", "MODERATE", "HIGH", "SEVERE"} else None,
            "Model": h["model"],
            "Checkpoints": h.get("checkpoints", ""),
            "GPS": (f"{h['lat']:.4f}, {h['lng']:.4f}"
                    if h.get("lat") is not None and h.get("lng") is not None else "—"),
            "Captured": _sanitize_csv_cell(h.get("taken_at") or "—"),
            "Camera": _sanitize_csv_cell(h.get("camera") or "—"),
        } for h in history])
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button(
            "Export history as CSV",
            data=df.to_csv(index=False).encode(),
            file_name=f"spillscan_history_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv", on_click="ignore",
        )
    except Exception:
        for h in history:
            st.write(h)



def main():
    page = workbench.sidebar_navigation(APP_VERSION, compact_available())
    if page == "Project Overview":
        research.overview()
    elif page == "Model Architectures":
        research.architectures(load_results())
    elif page == "Training Results":
        research.training_results(load_results(), RESULTS_DIR)
    elif page == "Retrain Models":
        page_retrain()
    elif page == "Model Comparison":
        research.comparison(load_results(), RESULTS_DIR)
    elif page == "Detect Oil Spill":
        page_predict()
    elif page == "Scan History":
        page_history()
    elif page == "About & Limitations":
        research.about(APP_VERSION)
    workbench.footer(APP_VERSION)


if __name__ == "__main__":
    main()
