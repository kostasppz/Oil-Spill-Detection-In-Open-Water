import streamlit as st
import torch
import numpy as np
from PIL import Image, ImageOps
import json
import os
import io
import time
import hashlib
import hmac
import tempfile
import logging
from pathlib import Path
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models import get_model, count_parameters
import detection as det
import retraining as rt

APP_VERSION = "2.1.0"
MAX_UPLOAD_MB = 20
MAX_INPUT_DIM = 4096
# Longest side (px) the annotated overlay is rendered at. The coarse model
# output is refined and drawn on this higher-resolution image so the highlight
# follows a smooth, edge-snapped boundary instead of a blocky 64px square.
DISPLAY_MAX = 768
# Decompression-bomb guard: refuse to fully decode images whose pixel count
# exceeds this ceiling. 50 MP comfortably covers any phone / drone shot
# while blocking crafted PNG/JPEG bombs that would exhaust memory.
Image.MAX_IMAGE_PIXELS = 50_000_000

LOGGER = logging.getLogger("spillscan")
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

META_DESCRIPTION = (
    "SpillScan is a research application for examining possible oil slicks "
    "in SAR, aerial, UAV and field imagery with three semantic-segmentation "
    "architectures. Results require independent expert verification."
)

st.set_page_config(
    page_title="SpillScan — Oil Spill Segmentation Research",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": META_DESCRIPTION,
        "Get help": None,
        "Report a bug": None,
    },
)


def _inject_seo_head():
    """Add a real <meta name='description'> tag (plus Open Graph / Twitter
    siblings and a canonical link) to the page <head>. Runs once per session so
    Lighthouse / crawlers can read it from the DOM. Non-critical: the caller
    wraps it so it can never break page rendering."""
    st.html(
        f"""
        <script>
        (function() {{
          let doc = document;
          try {{
            if (window.parent && window.parent !== window
                && window.parent.document && window.parent.document.head) {{
              doc = window.parent.document;
            }}
          }} catch (e) {{ doc = document; }}
          if (!doc || !doc.head) return;
          const head = doc.head;
          const upsert = (selector, build) => {{
            let el = head.querySelector(selector);
            if (!el) {{ el = build(); head.appendChild(el); }}
            return el;
          }};
          const desc = {META_DESCRIPTION!r};
          const title = "SpillScan — Oil Spill Segmentation Research";

          upsert('meta[name="description"]', () => {{
            const m = doc.createElement('meta');
            m.setAttribute('name', 'description');
            return m;
          }}).setAttribute('content', desc);

          upsert('meta[name="robots"]', () => {{
            const m = doc.createElement('meta');
            m.setAttribute('name', 'robots');
            return m;
          }}).setAttribute('content', 'index, follow');

          upsert('meta[property="og:title"]', () => {{
            const m = doc.createElement('meta');
            m.setAttribute('property', 'og:title');
            return m;
          }}).setAttribute('content', title);

          upsert('meta[property="og:description"]', () => {{
            const m = doc.createElement('meta');
            m.setAttribute('property', 'og:description');
            return m;
          }}).setAttribute('content', desc);

          upsert('meta[property="og:type"]', () => {{
            const m = doc.createElement('meta');
            m.setAttribute('property', 'og:type');
            return m;
          }}).setAttribute('content', 'website');

          upsert('meta[name="twitter:card"]', () => {{
            const m = doc.createElement('meta');
            m.setAttribute('name', 'twitter:card');
            return m;
          }}).setAttribute('content', 'summary_large_image');

          upsert('link[rel="canonical"]', () => {{
            const l = doc.createElement('link');
            l.setAttribute('rel', 'canonical');
            return l;
          }}).setAttribute('href', doc.location.origin + '/');
        }})();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


try:
    _inject_seo_head()
except Exception:
    # SEO meta injection is a nice-to-have; never let it break the app.
    pass

CUSTOM_CSS = """
<style>
    :root {
        --ocean-950: #06111A;
        --ocean-900: #0A1823;
        --ocean-800: #102635;
        --line: rgba(125, 169, 189, .18);
        --text-soft: #A8BBC7;
        --mint: #22D3A7;
        --blue: #60A5FA;
    }
    .stApp {
        background:
            radial-gradient(circle at 82% 2%, rgba(34, 211, 167, .08), transparent 26rem),
            radial-gradient(circle at 8% 28%, rgba(96, 165, 250, .07), transparent 24rem),
            var(--ocean-950);
    }
    .main .block-container {
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }
    h1, h2, h3 { letter-spacing: -0.02em; }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #081722 0%, #0B1E2A 100%);
        border-right: 1px solid var(--line);
    }
    .hero {
        position: relative;
        overflow: hidden;
        background: linear-gradient(135deg, rgba(13, 39, 53, .96), rgba(13, 66, 71, .90));
        padding: 3rem 2.4rem; border-radius: 24px; margin-bottom: 1.75rem;
        border: 1px solid rgba(34, 211, 167, 0.28);
        box-shadow: 0 22px 60px rgba(0, 0, 0, .24);
    }
    .hero::after {
        content: ""; position: absolute; width: 260px; height: 260px;
        right: -90px; top: -125px; border-radius: 50%;
        background: rgba(34, 211, 167, .11); filter: blur(2px);
    }
    .hero h1 { color: #FFFFFF; font-size: clamp(2.25rem, 5vw, 3.4rem); margin: .8rem 0 .65rem 0; }
    .hero p { color: #C4D4DC; font-size: 1.08rem; line-height: 1.65; margin: 0; max-width: 820px; }
    .pill {
        display: inline-block; padding: 4px 12px; border-radius: 999px;
        background: rgba(34, 211, 167, 0.14); color: var(--mint);
        font-size: 0.78rem; font-weight: 600; letter-spacing: 0.03em;
        margin-right: 8px; border: 1px solid rgba(34, 211, 167, 0.35);
    }
    .stat-card {
        height: 100%;
        background: linear-gradient(160deg, rgba(16, 38, 53, .92), rgba(10, 27, 39, .92));
        border: 1px solid var(--line);
        border-radius: 16px; padding: 1.2rem 1.25rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, .13);
        transition: transform .16s ease, border-color .16s ease;
    }
    .stat-card:hover { transform: translateY(-2px); border-color: rgba(34, 211, 167, .34); }
    .stat-card .label { color: var(--text-soft); font-size: .78rem;
        text-transform: uppercase; letter-spacing: .08em; }
    .stat-card .value { color: #F3FAFC; font-size: 1.8rem;
        font-weight: 700; margin-top: 4px; }
    .stat-card .sub { color: var(--mint); font-size: .82rem; margin-top: 2px; }
    .method-note {
        display: grid; grid-template-columns: auto 1fr; gap: .9rem;
        align-items: center; padding: .95rem 1.1rem; margin: 0 0 1.35rem;
        border: 1px solid rgba(96, 165, 250, .24); border-radius: 14px;
        background: rgba(96, 165, 250, .07); color: #C9D9E2;
    }
    .method-note b { color: #EAF5FA; }
    .alert-danger {
        background: linear-gradient(90deg, rgba(255,71,87,0.18), rgba(255,71,87,0.05));
        border-left: 4px solid #FF4757; padding: 1rem 1.2rem;
        border-radius: 10px; color: #FFE8EA; margin: 1rem 0;
    }
    .alert-warn {
        background: linear-gradient(90deg, rgba(255,165,2,0.18), rgba(255,165,2,0.05));
        border-left: 4px solid #FFA502; padding: 1rem 1.2rem;
        border-radius: 10px; color: #FFF0D6; margin: 1rem 0;
    }
    .alert-ok {
        background: linear-gradient(90deg, rgba(0,212,170,0.18), rgba(0,212,170,0.05));
        border-left: 4px solid #00D4AA; padding: 1rem 1.2rem;
        border-radius: 10px; color: #D8FFF4; margin: 1rem 0;
    }
    .source-tag {
        display: inline-block; padding: 3px 10px; border-radius: 6px;
        background: #1A2540; color: #7AB8FF; font-size: .75rem;
        margin: 2px 4px 2px 0; border: 1px solid #2A3F66;
    }
    div[data-testid="stMetric"] {
        background: rgba(13, 30, 44, .92); border: 1px solid var(--line);
        border-radius: 14px; padding: 1rem;
    }
    div[data-testid="stFileUploaderDropzone"] {
        background: rgba(13, 30, 44, .78); border: 1px dashed rgba(34, 211, 167, .45);
        border-radius: 16px;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--line); border-radius: 18px;
        background: rgba(8, 23, 34, .44);
    }
    .stButton > button, .stDownloadButton > button { font-weight: 650; }
    @media (max-width: 700px) {
        .main .block-container { padding-top: 1.2rem; }
        .hero { padding: 2rem 1.25rem; border-radius: 18px; }
        .hero p { font-size: 1rem; }
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

MODEL_DIR = "saved_models"
RESULTS_DIR = "results"
TARGET_SIZE = 64
MODEL_NAMES = ["CNN", "DeepLabV3+", "Hybrid CNN-Transformer"]
MODEL_FILES = {
    "CNN": "CNN.pth",
    "DeepLabV3+": "DeepLabV3plus.pth",
    "Hybrid CNN-Transformer": "Hybrid_CNN-Transformer.pth",
}

# Models hosted remotely instead of in saved_models/ (keeps the 66MB DeepLabV3+
# weights out of the repo). Each entry has the Google Drive file id and the
# expected SHA-256 of the weights; the file is downloaded once to a local cache
# on first use, integrity-checked, then loaded from there.
MODEL_REMOTE_GDRIVE = {
    "DeepLabV3+": {
        "id": "19lyQ-IJt3AEggySgcEIqUiaHMIv2xY1t",
        "sha256": "0c033c65460c420771f500fdd2ab63671335099e465f58a1607b6c6b7ae1c69b",
    },
}
MODEL_CACHE_DIR = os.path.join(tempfile.gettempdir(), "spillscan_model_cache")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_model_available(model_name):
    """Whether a model's weights can be obtained. Remote models are always
    available (downloaded on demand); local models require the file to exist."""
    if model_name in MODEL_REMOTE_GDRIVE:
        return True
    return os.path.exists(os.path.join(MODEL_DIR, MODEL_FILES[model_name]))


def _resolve_model_path(model_name):
    """Return a local path to the model weights.

    Remote-hosted models (e.g. DeepLabV3+ on Google Drive) are downloaded once
    to a local cache on first use, verified against their expected SHA-256, then
    loaded from there; everything else is read from saved_models/. Returns None
    if the weights cannot be obtained or fail the integrity check.
    """
    filename = MODEL_FILES[model_name]
    remote = MODEL_REMOTE_GDRIVE.get(model_name)
    if remote is not None:
        os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
        cache_path = os.path.join(MODEL_CACHE_DIR, filename)
        expected = remote["sha256"]
        # Reuse a previously cached file only if it matches the expected hash.
        if os.path.exists(cache_path) and _sha256(cache_path) == expected:
            return cache_path
        # Download to a unique temp file, verify, then atomically move into place
        # so a partial/corrupt download is never accepted as the cache.
        fd, tmp_path = tempfile.mkstemp(
            prefix=f"{filename}.", suffix=".tmp", dir=MODEL_CACHE_DIR
        )
        os.close(fd)
        try:
            import gdown
            downloaded = gdown.download(
                id=remote["id"], output=tmp_path, quiet=True
            )
            if not downloaded:
                return None
            if not os.path.exists(tmp_path) or _sha256(tmp_path) != expected:
                LOGGER.error("Integrity check failed for model %s", model_name)
                return None
            os.replace(tmp_path, cache_path)
            return cache_path
        except Exception:
            LOGGER.exception("Unable to resolve weights for %s", model_name)
            return None
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
    local_path = os.path.join(MODEL_DIR, filename)
    if not os.path.exists(local_path):
        return None
    results = load_results() or {}
    expected = results.get(model_name, {}).get("checkpoint_sha256")
    if expected and _sha256(local_path) != expected:
        LOGGER.error("Integrity check failed for published model %s", model_name)
        return None
    return local_path


@st.cache_resource
def load_model(model_name, candidate_path=None, candidate_sha=None):
    """Load a published or session-candidate model without mutating the cache."""
    del candidate_sha  # included in the cache key so changed files reload safely
    model_path = candidate_path or _resolve_model_path(model_name)
    if model_path is None:
        return None
    try:
        model = get_model(model_name)
        model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
        model.eval()
        return model
    except Exception:
        LOGGER.exception("Unable to load model %s", model_name)
        return None


def _active_candidate(model_name):
    candidate = st.session_state.get("_active_candidates", {}).get(model_name)
    if not candidate:
        return None
    if not os.path.exists(candidate.get("path", "")):
        st.session_state.get("_active_candidates", {}).pop(model_name, None)
        return None
    return candidate


def get_runtime_model(model_name):
    """Return the active session candidate, otherwise the published model."""
    candidate = _active_candidate(model_name)
    if candidate:
        return load_model(model_name, candidate["path"], candidate["sha256"])
    return load_model(model_name)


def _runtime_signature(model_name):
    candidate = _active_candidate(model_name)
    return candidate["sha256"][:12] if candidate else "published"


def load_results():
    results_path = os.path.join(RESULTS_DIR, "results.json")
    if not os.path.exists(results_path):
        return None
    try:
        with open(results_path, 'r') as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        LOGGER.exception("Unable to read training results from %s", results_path)
        return None


class ImageTooLargeError(Exception):
    pass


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


def preprocess_image(uploaded_image):
    """Open an upload safely. Honours EXIF orientation (phone photos),
    enforces a size cap, and downsizes huge images before model input."""
    # File-size sanity check (Streamlit objects expose .size)
    size_bytes = getattr(uploaded_image, "size", None)
    if size_bytes is not None and size_bytes > MAX_UPLOAD_MB * 1024 * 1024:
        raise ImageTooLargeError(
            f"File is {size_bytes / (1024*1024):.1f} MB — please upload an image "
            f"smaller than {MAX_UPLOAD_MB} MB."
        )

    try:
        image = Image.open(uploaded_image)
        # Probe dimensions before decoding pixels (cheap header read)
        w, h = image.size
        if w * h > Image.MAX_IMAGE_PIXELS:
            raise ImageTooLargeError(
                f"Image is {w}×{h} ({w*h/1e6:.1f} MP) — please upload an "
                f"image under {Image.MAX_IMAGE_PIXELS/1e6:.0f} MP."
            )
        image = ImageOps.exif_transpose(image).convert('RGB')
    except Image.DecompressionBombError:
        raise ImageTooLargeError(
            "This image looks like a decompression bomb and was rejected for safety."
        )

    # Hard ceiling on dimensions to avoid OOM on very large drone shots
    if max(image.size) > MAX_INPUT_DIM:
        image.thumbnail((MAX_INPUT_DIM, MAX_INPUT_DIM), Image.BILINEAR)

    image_resized = image.resize((TARGET_SIZE, TARGET_SIZE), Image.BILINEAR)
    image_array = np.array(image_resized, dtype=np.float32) / 255.0
    image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)
    return image, image_resized, image_tensor


def get_best_model_name(results):
    recommended = [
        name for name, data in results.items()
        if data.get("deployment_recommended") and is_model_available(name)
    ]
    if recommended:
        return recommended[0]
    best_name = None
    best_iou = 0
    for name, data in results.items():
        iou = data['test_metrics']['iou']
        if iou > best_iou:
            best_iou = iou
            best_name = name
    return best_name


NAV_PAGES = [
    "Detect Oil Spill", "Retrain Models", "Scan History", "Project Overview",
    "Model Architectures", "Training Results", "Model Comparison",
    "About & Limitations",
]


SEVERITY_RANK = {"CLEAR": 0, "CLEAN": 0, "INCONCLUSIVE": 1,
                 "LOW": 1, "MODERATE": 2, "HIGH": 3, "SEVERE": 4}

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
                scan_key=None):
    """Record a scan in the in-session history (capped at 25 most recent).

    `scan_key` identifies one logical analysis (same image/model/threshold). When
    provided, a rerun of the same analysis — e.g. after the user saves a location
    — updates the existing entry in place instead of appending a duplicate.
    """
    history = st.session_state.setdefault("scan_history", [])
    entry = {
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "severity": severity_label,
        "oil_pct": float(oil_pct),
        "model": model_name,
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

    with st.container(border=True):
        st.markdown("##### 📍 Image details")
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

        # Manual location entry — open by default when no GPS was found.
        with st.expander(
            "✏️  Edit location" if has_gps else "📍  Add location for this photo",
            expanded=not has_gps,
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
                        "💾  Save location", type="primary", use_container_width=True,
                    )
                with bc2:
                    cleared = st.form_submit_button(
                        "Clear", use_container_width=True,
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
        st.markdown("#### 🚨 Report this spill to authorities")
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


def render_sidebar():
    with st.sidebar:
        st.markdown("### ◉  SpillScan")
        st.caption("Oil-spill segmentation research workbench")
        st.divider()

        # Honour programmatic navigation from in-page buttons
        if "_goto" in st.session_state:
            target = st.session_state.pop("_goto")
            if target in NAV_PAGES:
                st.session_state["_nav"] = target

        page = st.radio(
            "Navigate", NAV_PAGES,
            key="_nav", label_visibility="collapsed",
        )
        st.divider()
        results = load_results()
        if results:
            best = get_best_model_name(results)
            if best:
                iou = results[best]['test_metrics']['iou']
                st.markdown("**Active model**")
                st.markdown(f"`{best}`")
                st.caption(f"Test IoU: {iou:.3f}")
        active_candidates = st.session_state.get("_active_candidates", {})
        if active_candidates:
            names = ", ".join(active_candidates)
            st.success(f"Session candidate active: {names}")
        st.divider()
        st.caption("Evaluated on SAR, aerial and UAV imagery")
        st.caption(f"v{APP_VERSION} · SpillScan")
        st.caption("⚠️ Research preview — not for emergency response")
    return page


def page_overview():
    st.markdown(
        """
        <div class="hero">
            <span class="pill">SEMANTIC SEGMENTATION</span>
            <span class="pill" style="background:rgba(122,184,255,0.15); color:#7AB8FF; border-color:rgba(122,184,255,0.35);">RESEARCH PREVIEW</span>
            <h1>SpillScan</h1>
            <p>An interactive research environment for examining possible oil
            slicks in SAR, aerial, UAV and field imagery. Three segmentation
            architectures provide pixel-level probability maps and comparable
            outputs for method evaluation.</p>
        </div>
        <div class="method-note">
            <span style="font-size:1.2rem;">◈</span>
            <div><b>Research scope.</b> A model result is decision support, not proof
            of contamination. Operational reports must be confirmed with domain
            experts, additional imagery and, where possible, field observations.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    results = load_results()
    best_name = get_best_model_name(results) if results else "—"
    best_iou = results[best_name]['test_metrics']['iou'] if results and best_name else 0
    total_train_imgs = "17K+"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="stat-card"><div class="label">Models</div>
        <div class="value">3</div><div class="sub">CNN · DeepLabV3+ · Hybrid</div></div>""",
        unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="stat-card"><div class="label">Data Sources</div>
        <div class="value">3</div><div class="sub">SAR · Aerial · UAV drone</div></div>""",
        unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="stat-card"><div class="label">Source Images</div>
        <div class="value">{total_train_imgs}</div><div class="sub">Available source corpus</div></div>""",
        unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="stat-card"><div class="label">Best Test IoU</div>
        <div class="value">{best_iou:.3f}</div><div class="sub">{best_name}</div></div>""",
        unsafe_allow_html=True)

    st.markdown(" ")
    st.subheader("Why three datasets?")
    st.markdown(
        """
        Real-world oil spill response cameras vary wildly — from radar satellites that
        see through clouds, to drones flying above shorelines, to a phone held over
        the side of a boat. By training on **three complementary corpora** we cover
        that full range.
        """
    )

    d1, d2, d3 = st.columns(3)
    with d1:
        st.markdown("""<div class="stat-card">
        <div class="label">🛰️  SAR Satellite</div>
        <div style='color:#E8EAF0; font-size:1.05rem; font-weight:600; margin-top:6px;'>Deep-SAR Oil Spill (SOS)</div>
        <div style='color:#8A94A6; font-size:.85rem; margin-top:4px;'>PALSAR + Sentinel-1 · 6,455 train / 1,615 held-out tiles</div>
        <div style='color:#7AB8FF; font-size:.78rem; margin-top:8px;'>Day/night · cloud-penetrating</div>
        </div>""", unsafe_allow_html=True)
    with d2:
        st.markdown("""<div class="stat-card">
        <div class="label">📡  Aerial Imagery</div>
        <div style='color:#E8EAF0; font-size:1.05rem; font-weight:600; margin-top:6px;'>sanikakulk / oil-spill</div>
        <div style='color:#8A94A6; font-size:.85rem; margin-top:4px;'>Kaggle · 1,002 train / 110 test images</div>
        <div style='color:#7AB8FF; font-size:.78rem; margin-top:8px;'>Mixed sensors · varied conditions</div>
        </div>""", unsafe_allow_html=True)
    with d3:
        st.markdown("""<div class="stat-card">
        <div class="label">🚁  UAV / Drone</div>
        <div style='color:#E8EAF0; font-size:1.05rem; font-weight:600; margin-top:6px;'>youssefahmedd03 / oil-spill</div>
        <div style='color:#8A94A6; font-size:.85rem; margin-top:4px;'>Roboflow UAV · 9,374 train / 181 val / 56 test</div>
        <div style='color:#7AB8FF; font-size:.78rem; margin-top:8px;'>Low-altitude · phone-similar viewpoint</div>
        </div>""", unsafe_allow_html=True)

    st.markdown(" ")
    st.subheader("The three models")
    st.markdown("""
    - **CNN (U-Net style)** — Classic encoder-decoder with skip connections. Fast, lightweight.
    - **DeepLabV3+** — Atrous Spatial Pyramid Pooling for multi-scale context. Strongest on diverse data.
    - **Hybrid CNN-Transformer** — CNN feature extractor with transformer attention at the bottleneck.
    """)

    st.markdown(" ")
    st.subheader("How it works")
    h1, h2, h3 = st.columns(3)
    with h1:
        st.markdown("**1 · Capture or upload**\n\nTake a photo with your phone camera, upload a drone shot, or drop in a satellite tile.")
    with h2:
        st.markdown("**2 · Model inference**\n\nThe selected model assigns an oil probability to each pixel and produces a heat map.")
    with h3:
        st.markdown("**3 · Risk report**\n\nGet an instant severity rating, oil-coverage percentage, and a downloadable overlay image.")

    st.markdown(" ")
    action1, action2 = st.columns([1, 1])
    with action1:
        if st.button("🛰️  Open Live Detector", type="primary", use_container_width=True):
            st.session_state["_goto"] = "Detect Oil Spill"
            st.rerun()
    with action2:
        if st.button("⚙️  Open Training Studio", use_container_width=True):
            st.session_state["_goto"] = "Retrain Models"
            st.rerun()


def page_architectures():
    st.title("Model Architectures")
    st.markdown("Detailed overview of the three deep learning models used for oil spill segmentation.")

    results = load_results()

    tab1, tab2, tab3 = st.tabs(["CNN (U-Net)", "DeepLabV3+", "Hybrid CNN-Transformer"])

    with tab1:
        st.subheader("CNN - U-Net Style Encoder-Decoder")
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("""
            **Architecture Overview:**

            The CNN model follows the classic U-Net architecture with an encoder-decoder structure
            and skip connections for preserving spatial information.

            **Encoder (Feature Extraction):**
            - Block 1: Input (3ch RGB) -> 32 channels -> MaxPool
            - Block 2: 32 -> 64 channels -> MaxPool
            - Block 3: 64 -> 128 channels -> MaxPool

            **Decoder (Mask Generation):**
            - Block 1: Upsample + Skip Connection -> 128+128 -> 64 channels
            - Block 2: Upsample + Skip Connection -> 64+64 -> 32 channels
            - Block 3: Upsample + Skip Connection -> 32+32 -> 32 channels
            - Final: 1x1 Conv -> Sigmoid

            **Key Features:**
            - Skip connections preserve spatial details
            - Batch normalization for training stability
            - Efficient and fast to train
            """)
        with col2:
            if results and "CNN" in results:
                st.metric("Parameters", f"{results['CNN']['num_parameters']:,}")
                st.metric("Best Val IoU", f"{max(results['CNN'].get('val_ious', [0])):.4f}")
                st.metric("Training Time", f"{results['CNN']['training_time']:.1f}s")

    with tab2:
        st.subheader("DeepLabV3+ with Custom ResNet Backbone")
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("""
            **Architecture Overview:**

            DeepLabV3+ is a multi-scale segmentation architecture that uses atrous (dilated)
            convolutions to capture context without losing as much spatial resolution.

            **Backbone (ResNet-style):**
            - Initial: 7x7 Conv, stride 2 -> MaxPool
            - Stage 1: 2 BasicBlocks, 64 channels
            - Stage 2: 2 BasicBlocks, 128 channels, stride 2
            - Stage 3: 2 BasicBlocks, 256 channels, stride 2
            - Stage 4: 2 BasicBlocks, 512 channels, stride 2

            **ASPP Module (Multi-scale Features):**
            - 1x1 convolution
            - Atrous convolutions at rates 6, 12, 18
            - Global average pooling branch

            **Decoder:**
            - Low-level features from Stage 1 (64 -> 48 channels)
            - Fuse ASPP output with low-level features
            - Two 3x3 conv layers -> 1x1 Conv -> Sigmoid

            **Key Features:**
            - Multi-scale feature extraction via ASPP
            - Rich feature hierarchy from ResNet backbone
            - Low-level feature fusion for fine boundaries
            """)
        with col2:
            if results and "DeepLabV3+" in results:
                st.metric("Parameters", f"{results['DeepLabV3+']['num_parameters']:,}")
                st.metric("Best Val IoU", f"{max(results['DeepLabV3+'].get('val_ious', [0])):.4f}")
                st.metric("Training Time", f"{results['DeepLabV3+']['training_time']:.1f}s")

    with tab3:
        st.subheader("Hybrid CNN-Transformer")
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("""
            **Architecture Overview:**

            This model combines the local feature extraction strengths of CNNs with the global
            attention capabilities of Transformers.

            **CNN Encoder:**
            - Block 1: Input (3ch RGB) -> 32 channels -> MaxPool
            - Block 2: 32 -> 64 channels -> MaxPool
            - Block 3: 64 -> 128 channels -> MaxPool

            **Transformer Bottleneck:**
            - Flatten spatial dimensions to sequence
            - Add learnable positional encoding
            - 4 Transformer encoder layers (d_model=128, 4 heads)
            - Reshape back to spatial dimensions

            **CNN Decoder:**
            - Block 1: Upsample + Skip -> 128+128 -> 64 channels
            - Block 2: Upsample + Skip -> 64+64 -> 32 channels
            - Block 3: Upsample + Skip -> 32+32 -> 16 channels
            - Final: 1x1 Conv -> Sigmoid

            **Key Features:**
            - Combines local (CNN) and global (Transformer) features
            - Self-attention captures long-range dependencies
            - Positional encoding preserves spatial awareness
            """)
        with col2:
            if results and "Hybrid CNN-Transformer" in results:
                st.metric("Parameters", f"{results['Hybrid CNN-Transformer']['num_parameters']:,}")
                st.metric("Best Val IoU", f"{max(results['Hybrid CNN-Transformer'].get('val_ious', [0])):.4f}")
                st.metric("Training Time", f"{results['Hybrid CNN-Transformer']['training_time']:.1f}s")


def page_training_results():
    st.title("Training Results")

    results = load_results()
    if not results:
        st.warning("No training results found. Please run the training script first: `python train.py`")
        return

    for model_name in MODEL_NAMES:
        if model_name not in results:
            continue
        data = results[model_name]
        st.subheader(f"{model_name}")

        best_val_iou = max(data.get('val_ious', [0]))
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Best Val IoU", f"{best_val_iou:.4f}")
        with col2:
            st.metric("Best Epoch", data.get('best_epoch', 0))
        with col3:
            st.metric("Parameters", f"{data['num_parameters']:,}")
        with col4:
            st.metric("Train Time", f"{data['training_time']:.1f}s")
        if data.get("best_threshold") is not None:
            st.caption(
                f"Validation-calibrated probability threshold: "
                f"{float(data['best_threshold']):.2f}"
            )

        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(6, 4))
            epochs = range(1, len(data['train_losses']) + 1)
            ax.plot(epochs, data['train_losses'], label='Train Loss', linewidth=2)
            ax.plot(epochs, data['val_losses'], label='Val Loss', linewidth=2)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss')
            ax.set_title(f'{model_name} - Loss Curves')
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)

        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(epochs, data['val_ious'], label='IoU', linewidth=2, color='green')
            ax.plot(epochs, data['val_dices'], label='Dice', linewidth=2, color='orange')
            ax.plot(epochs, data['val_accuracies'], label='Accuracy', linewidth=2, color='blue')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Score')
            ax.set_title(f'{model_name} - Validation Metrics')
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)

        test = data['test_metrics']
        st.markdown("**Test Set Metrics:**")
        test_cols = st.columns(6)
        metric_labels = ['Accuracy', 'IoU', 'Dice', 'Precision', 'Recall', 'F1 Score']
        metric_keys = ['accuracy', 'iou', 'dice', 'precision', 'recall', 'f1_score']
        for i, (label, key) in enumerate(zip(metric_labels, metric_keys)):
            with test_cols[i]:
                st.metric(label, f"{test[key]:.4f}")

        st.divider()

    sample_dir = RESULTS_DIR
    any_samples = False
    for model_name in MODEL_NAMES:
        name_clean = model_name.replace(' ', '_').replace('+', 'plus')
        sample_path = os.path.join(sample_dir, f"{name_clean}_sample_1.png")
        if os.path.exists(sample_path):
            any_samples = True
            st.subheader(f"Sample Predictions - {model_name}")
            sample_cols = st.columns(3)
            for idx in range(3):
                path = os.path.join(sample_dir, f"{name_clean}_sample_{idx+1}.png")
                if os.path.exists(path):
                    with sample_cols[idx]:
                        st.image(path, use_container_width=True)
    if not any_samples:
        st.info("Sample prediction images haven't been generated yet. "
                "They will appear here after running `python train.py`. "
                "Meanwhile, try the **Detect Oil Spill** page to test the live models on your own image.")


def page_comparison():
    st.title("Model Comparison")

    results = load_results()
    if not results:
        st.warning("No training results found. Please run the training script first: `python train.py`")
        return

    best_model = get_best_model_name(results)
    st.success(f"Best Model: **{best_model}** (based on IoU score)")

    st.subheader("Test Metrics Comparison")
    import plotly.graph_objects as go

    metric_names = ['accuracy', 'iou', 'dice', 'precision', 'recall', 'f1_score']
    metric_labels = ['Accuracy', 'IoU', 'Dice', 'Precision', 'Recall', 'F1 Score']
    colors = ['#3498db', '#e74c3c', '#2ecc71']

    fig = go.Figure()
    for i, model_name in enumerate(MODEL_NAMES):
        if model_name not in results:
            continue
        values = [results[model_name]['test_metrics'][m] for m in metric_names]
        fig.add_trace(go.Bar(
            name=model_name,
            x=metric_labels,
            y=values,
            marker_color=colors[i],
            text=[f"{v:.4f}" for v in values],
            textposition='auto',
        ))

    fig.update_layout(
        barmode='group',
        yaxis_title='Score',
        yaxis_range=[0, 1],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Detailed Comparison Table")
    table_data = []
    for model_name in MODEL_NAMES:
        if model_name not in results:
            continue
        r = results[model_name]
        tm = r['test_metrics']
        table_data.append({
            "Model": model_name,
            "Parameters": f"{r['num_parameters']:,}",
            "Accuracy": f"{tm['accuracy']:.4f}",
            "IoU": f"{tm['iou']:.4f}",
            "Dice": f"{tm['dice']:.4f}",
            "Precision": f"{tm['precision']:.4f}",
            "Recall": f"{tm['recall']:.4f}",
            "F1 Score": f"{tm['f1_score']:.4f}",
            "Training Time (s)": f"{r['training_time']:.1f}",
            "Best Epoch": r['best_epoch'],
        })
    st.dataframe(table_data, use_container_width=True, hide_index=True)

    st.subheader("Training Loss Comparison")
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, model_name in enumerate(MODEL_NAMES):
        if model_name not in results:
            continue
        losses = results[model_name]['train_losses']
        epochs = range(1, len(losses) + 1)
        ax.plot(epochs, losses, label=model_name, linewidth=2, color=colors[i])
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Training Loss')
    ax.set_title('Training Loss Curves - All Models')
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Validation IoU Comparison")
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, model_name in enumerate(MODEL_NAMES):
        if model_name not in results:
            continue
        ious = results[model_name]['val_ious']
        epochs = range(1, len(ious) + 1)
        ax.plot(epochs, ious, label=model_name, linewidth=2, color=colors[i])
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation IoU')
    ax.set_title('Validation IoU Curves - All Models')
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Model Summary")
    st.markdown(f"""
    | Feature | CNN (U-Net) | DeepLabV3+ | Hybrid CNN-Transformer |
    |---------|-------------|------------|------------------------|
    | Type | Encoder-Decoder | ASPP + Decoder | CNN + Transformer |
    | Skip Connections | Yes | Low-level fusion | Yes |
    | Multi-scale | No | Yes (ASPP) | Global attention |
    | Best For | Fast training | High accuracy | Long-range patterns |
    """)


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
            if st.button("Lock", use_container_width=True, key="lock_training"):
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
    active = _active_candidate(name)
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
                f"Independent test IoU {test.get('iou', 0):.3f} · "
                f"recall {test.get('recall', 0):.3f} · "
                f"precision {test.get('precision', 0):.3f}"
            )

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download candidate checkpoint",
                data=Path(candidate["path"]).read_bytes(),
                file_name=Path(candidate["path"]).name,
                mime="application/octet-stream",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "Download run report",
                data=candidate["report_json"],
                file_name=(
                    "spillscan_"
                    + name.replace("+", "plus").replace(" ", "_").lower()
                    + "_run.json"
                ),
                mime="application/json",
                use_container_width=True,
            )

        a1, a2 = st.columns(2)
        with a1:
            if st.button(
                "Active for this session" if active else "Activate candidate for detection",
                disabled=bool(active) or not gate_passed,
                type="primary",
                use_container_width=True,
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
                use_container_width=True,
                key=f"restore_{candidate['sha256']}",
            ):
                st.session_state.get("_active_candidates", {}).pop(name, None)
                st.session_state.pop("_pred_cache", None)
                st.session_state.pop("_pred_cache_cmp", None)
                st.rerun()


def page_retrain():
    st.markdown(
        """
        <div class="hero">
            <span class="pill">CONTROLLED RETRAINING</span>
            <h1>Model Training Studio</h1>
            <p>Fine-tune a candidate checkpoint, calibrate its operating
            threshold on validation data, inspect the evidence, and activate it
            for this browser session without overwriting the published model.</p>
        </div>
        <div class="method-note">
            <span style="font-size:1.2rem;">✓</span>
            <div><b>Validation gate.</b> Candidate selection balances oil-region
            overlap, recall and clean-water false alarms. Test data is evaluated
            only after the checkpoint and threshold have been selected.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    d1, d2, d3 = st.columns(3)
    with d1:
        st.metric("Compute device", device_name)
    with d2:
        st.metric("Acceleration", "CUDA + AMP" if torch.cuda.is_available() else "CPU mode")
    with d3:
        st.metric("Published models", len([n for n in MODEL_NAMES if is_model_available(n)]))

    candidates = st.session_state.get("_training_candidates", {})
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
                    "The full corpus combines SAR, aerial, UAV and clean-water "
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
                max_train = st.slider("Maximum training images", 500, 10000, 6000, 500)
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
        use_container_width=True,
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
                    "Resolving the versioned Deep-SAR, aerial, UAV and "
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
                    synth_frac=0.25,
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
                test_loader = balanced["oil_test"]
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

        training_model = get_model(model_name)
        if warm_start:
            source_model = get_runtime_model(model_name)
            if source_model is None:
                st.warning("The current checkpoint was unavailable; training from scratch.")
            else:
                training_model.load_state_dict(
                    {
                        key: value.detach().cpu().clone()
                        for key, value in source_model.state_dict().items()
                    }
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
            checkpoint, _candidate_directory(), model_name
        )
        verified_model, verified_sha = rt.load_verified_checkpoint(
            candidate_path, lambda: get_model(model_name), candidate_sha
        )
        result["model"] = verified_model
        quality_gate = rt.candidate_quality_gate(result["best_metrics"], test_metrics)
        report = {key: value for key, value in result.items() if key != "model"}
        report["dataset"] = dataset_summary
        report["test_metrics"] = test_metrics
        report["checkpoint_sha256"] = candidate_sha
        report["checkpoint_reload_verified"] = verified_sha == candidate_sha
        report["quality_gate"] = quality_gate
        report["created_at_utc"] = datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
        candidate = {
            **report,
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


def _severity_for(oil_pct: float):
    if oil_pct < 1:
        return ("CLEAN", "#00D4AA", "alert-ok",
                "No significant oil signature detected — water appears clear.")
    if oil_pct < 10:
        return ("LOW", "#7AB8FF", "alert-ok",
                "Small isolated patches detected. Monitor the area.")
    if oil_pct < 30:
        return ("MODERATE", "#FFA502", "alert-warn",
                "Noticeable oil coverage. Consider response measures.")
    if oil_pct < 60:
        return ("HIGH", "#FF7F50", "alert-warn",
                "Substantial contamination. Immediate response recommended.")
    return ("SEVERE", "#FF4757", "alert-danger",
            "Critical spill detected across most of the frame. Urgent action required.")


RECOMMENDED_ACTIONS = {
    "CLEAN": [
        "No oil signature detected — no action required.",
        "Re-scan periodically if you are monitoring a known-risk area.",
    ],
    "LOW": [
        "Possible light sheen or early-stage spill — confirm with a second image or a closer pass.",
        "Log the location, time and weather; note any nearby vessels or platforms.",
        "Keep monitoring: small slicks can spread quickly with wind and current.",
    ],
    "MODERATE": [
        "Likely a genuine slick — document it with GPS, timestamp and several photos.",
        "Notify the relevant maritime authority (see the hotlines below).",
        "Track the drift direction and identify a possible source if a vessel/platform is visible.",
    ],
    "HIGH": [
        "Significant contamination — report to the national response authority promptly.",
        "Capture wide and close-up imagery plus GPS and time for the incident record.",
        "Avoid disturbing the area; if you are on the water, keep clear.",
    ],
    "SEVERE": [
        "Major spill covering most of the frame — contact emergency response immediately.",
        "Provide exact coordinates, time and imagery to responders.",
        "Treat as a hazardous environmental incident; do not attempt cleanup unaided.",
    ],
    "INCONCLUSIVE": [
        "Not a confirmed detection — the model gave a weak, ambiguous signal. Do not "
        "report this as a spill on the strength of this result alone.",
        "Re-capture the same water closer and with less glare/whitecaps, then re-scan.",
        "Trust your own eyes: if you can see a sheen, rainbow film or dark slick, "
        "document it and report it regardless of this tool.",
        "If you suspect a real spill, escalate to a trained responder for verification.",
    ],
    "CLEAR": [
        "No oil-like signature stood out from the water in this image.",
        "This is not a guarantee the water is clean — these research-grade models can "
        "miss genuine spills, especially thin sheens or unusual conditions.",
        "Re-scan periodically if you are monitoring a known-risk area, and rely on "
        "direct observation for anything you can see.",
    ],
}


def _recommended_actions(severity):
    return RECOMMENDED_ACTIONS.get(severity, RECOMMENDED_ACTIONS["MODERATE"])


def _status_presentation(status, oil_pct):
    """Map a decide_detection status to a display badge.

    Returns (label, color, css_class, description, is_confirmed). Only a
    CONFIRMED_OIL status is allowed to present a severity rating and an oil
    coverage figure — everything else abstains honestly.
    """
    if status == det.CONFIRMED_OIL:
        label, color, css, desc = _severity_for(oil_pct)
        if label == "CLEAN":
            # A confirmed high-confidence core means oil IS present, even over a
            # small area — never label a confirmed detection "clean".
            label, color, css, desc = (
                "LOW", "#7AB8FF", "alert-ok",
                "Confirmed oil signature over a small area. Monitor closely.")
        return (label, color, css, desc, True)
    if status == det.INCONCLUSIVE:
        return ("INCONCLUSIVE", "#FFA502", "alert-warn",
                "The model saw an ambiguous signal but is not confident enough to "
                "confirm oil. Treat as unverified — verify before acting on it.",
                False)
    return ("NO CLEAR SIGNATURE", "#7AB8FF", "alert-ok",
            "No oil-like signature stood out from the water. This is not a guarantee "
            "the water is clean — these models can miss real spills.", False)


def _build_text_report(info, meta, model_label, severity, accuracy_mode, threshold,
                       status="confirmed_oil", reason=None, max_prob=None):
    """Assemble a plain-text incident report for download."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    L = []
    L.append("SPILLSCAN — OIL SPILL DETECTION REPORT")
    L.append("=" * 52)
    L.append(f"Generated       : {ts}")
    L.append(f"Model           : {model_label}")
    L.append(f"Detection mode  : {accuracy_mode}")
    L.append(f"Sensitivity     : {threshold:.2f}")
    L.append("")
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
        L.append(f"  Candidate signal area  : {info['coverage_pct']:.2f}% of frame")
        L.append("")
    else:
        L.append(f"Severity             : {severity}")
        L.append(f"Oil coverage         : {info['coverage_pct']:.2f}% of frame")
        L.append(f"Distinct slicks      : {info['n_slicks']}")
        L.append(f"Largest slick        : {info['largest_pct']:.2f}% of frame")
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


def _render_overlay(display_rgb, mask_bool, info, model_label,
                    status="confirmed_oil"):
    """Render a modern annotated side-by-side: original | refined overlay.

    Draws on the high-resolution display image: a translucent fill over the
    detected pixels, a glowing contour following the boundary, and (for a
    CONFIRMED detection) a dashed bounding box + size label per slick. For an
    INCONCLUSIVE result the same region is shown in amber and clearly labelled
    "unconfirmed signal" so it is never mistaken for a confirmed spill. Returns
    PNG bytes for download.
    """
    from matplotlib import patches, patheffects

    img = np.asarray(display_rgb)
    H, W = img.shape[:2]
    mask_bool = np.asarray(mask_bool, dtype=bool)
    has_detection = bool(mask_bool.any())
    confirmed = status == det.CONFIRMED_OIL

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), facecolor="#0E1117")
    for ax in axes:
        ax.set_facecolor("#0E1117")
        ax.axis('off')
        ax.set_xlim(0, W); ax.set_ylim(H, 0)

    axes[0].imshow(img)
    axes[0].set_title("Original", color="#E8EAF0", fontsize=12, pad=10)

    axes[1].imshow(img)

    if not has_detection:
        axes[1].set_title(f"{model_label} — no clear signature",
                          color="#7AB8FF", fontsize=12, pad=10)
        axes[1].text(W / 2, H / 2, "NO CLEAR SIGNATURE",
                     ha='center', va='center',
                     color="#7AB8FF", fontsize=20, fontweight='bold',
                     path_effects=[patheffects.withStroke(
                         linewidth=4, foreground="#0E1117")])
    else:
        # Confirmed oil = warm red/yellow; inconclusive = amber "unconfirmed".
        if confirmed:
            fill_rgba = (1.0, 0.27, 0.0, 0.30)
            contours = [(7.0, 0.16, "#FF3B30"), (4.0, 0.34, "#FFB000"),
                        (2.2, 1.00, "#FFE600")]
            title = (f"{model_label} — oil spill · "
                     f"{info['coverage_pct']:.1f}% coverage · "
                     f"{info['n_slicks']} slick{'s' if info['n_slicks'] != 1 else ''}")
            title_color = "#FFE600"
        else:
            fill_rgba = (1.0, 0.65, 0.0, 0.18)
            contours = [(5.0, 0.20, "#FFA502"), (2.2, 0.85, "#FFC766")]
            title = (f"{model_label} — unconfirmed signal · NOT a confirmed "
                     f"detection")
            title_color = "#FFA502"

        fill = np.zeros((H, W, 4), dtype=np.float32)
        fill[mask_bool] = fill_rgba
        axes[1].imshow(fill)
        for lw, alpha, color in contours:
            axes[1].contour(mask_bool.astype(float), levels=[0.5],
                            colors=[color], linewidths=lw, alpha=alpha)

        # Dashed bounding box + size label only for CONFIRMED slicks — an
        # unconfirmed signal must not be annotated as if it were measured oil.
        if confirmed:
            for i, s in enumerate(info["slicks"][:4]):
                x0, y0, x1, y1 = s["bbox"]
                axes[1].add_patch(patches.Rectangle(
                    (x0, y0), x1 - x0, y1 - y0, fill=False,
                    edgecolor="#FFE600", linewidth=1.3, alpha=0.85,
                    linestyle=(0, (4, 2))))
                axes[1].text(
                    x0, max(0, y0 - 4), f"#{i+1} · {s['area_pct']:.1f}%",
                    color="#0E1117", fontsize=8, fontweight='bold', va='bottom',
                    bbox=dict(boxstyle="round,pad=0.2", fc="#FFE600",
                              ec="none", alpha=0.9))

        axes[1].set_title(title, color=title_color, fontsize=12, pad=10)
        axes[1].text(
            W - 4, H - 6, "SpillScan",
            color="#FFFFFF", fontsize=8, ha='right', va='bottom',
            alpha=0.65,
            path_effects=[patheffects.withStroke(linewidth=2, foreground="#0E1117")],
        )

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches='tight',
                facecolor="#0E1117")
    st.pyplot(fig)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def page_predict():
    st.markdown(
        """
        <div class="hero">
            <span class="pill">LIVE DETECTOR</span>
            <h1>Analyse an Image</h1>
            <p>Take a photo with your phone or drone, upload a satellite tile,
            and inspect the segmentation, confidence pattern and downloadable
            report overlay. Always verify a suspected spill independently.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    results = load_results()
    best_model_name = get_best_model_name(results) if results else "CNN"

    models_available = [name for name in MODEL_NAMES if is_model_available(name)]

    if not models_available:
        st.error("No trained models found. Please run the training script first: `python train.py`")
        st.code("python train.py", language="bash")
        return

    with st.container(border=True):
        col1, col2 = st.columns([2, 1])
        with col1:
            default_idx = models_available.index(best_model_name) if best_model_name in models_available else 0
            selected_model = st.selectbox(
                "🧠 Model",
                models_available,
                index=default_idx,
                help="Pick a segmentation model. The default is the best-performing one on test data."
            )
            selected_candidate = _active_candidate(selected_model)
            if selected_candidate:
                candidate_metrics = selected_candidate.get("best_metrics", {})
                st.success(
                    f"Session candidate active · validation IoU "
                    f"{candidate_metrics.get('iou', 0):.3f} · recall "
                    f"{candidate_metrics.get('recall', 0):.3f}"
                )
            elif results and selected_model in results:
                m = results[selected_model]['test_metrics']
                st.caption(f"Test IoU **{m['iou']:.3f}** · Dice **{m['dice']:.3f}** · "
                           f"Accuracy **{m['accuracy']:.3f}**")
        with col2:
            compare_all = st.toggle("Compare all 3 models", value=False,
                                    help="Run every model and show predictions side-by-side")
            threshold_default = (
                float(selected_candidate["best_threshold"])
                if selected_candidate
                else float(
                    (results or {}).get(selected_model, {}).get("best_threshold", 0.65)
                )
            )
            threshold = st.slider("Detection threshold", 0.30, 0.90,
                                  min(0.90, max(0.30, threshold_default)), 0.05,
                                  help="Minimum model probability for a pixel to count as a "
                                       "candidate. Higher = stricter. Confirmation also "
                                       "requires a decisive high-confidence core, so this "
                                       "only tunes the candidate region — it cannot force a "
                                       "weak, ambiguous signal to be reported as oil.")
            accuracy_mode = st.selectbox(
                "🎯 Detection mode",
                [
                    "High (8× TTA)",
                    "Detailed (overlapping tiles)",
                    "Maximum (3-model ensemble)",
                    "Standard (fast)",
                ],
                index=0,
                help="High: averages 8 rotated/flipped passes of one model for steadier, "
                     "more stable masks. Detailed: preserves small features with "
                     "overlapping native-resolution tiles plus a global view. Maximum: "
                     "combines all three models and reports "
                     "how strongly they agree (consensus-checked, a little slower). "
                     "Standard: a single fast pass. These reduce run-to-run noise; they "
                     "do not change the underlying model accuracy.",
                disabled=compare_all,
            )
            if compare_all:
                accuracy_mode = "High (8× TTA)"
                st.caption("Compare mode runs each model once with 8× TTA.")

    st.markdown("### 📷  Capture or upload an image")
    tab_upload, tab_camera = st.tabs(["📁 Upload file", "📸 Use camera"])
    image_source = None
    with tab_camera:
        st.caption("Hold your phone over open water, or point at a drone screen. "
                   "Works directly in the browser — no app required.")
        if "camera_on" not in st.session_state:
            st.session_state.camera_on = False

        if not st.session_state.camera_on:
            c1, c2 = st.columns([1, 3])
            with c1:
                if st.button("📸 Open camera", type="primary", use_container_width=True):
                    st.session_state.camera_on = True
                    st.rerun()
            with c2:
                st.caption("Your camera stays off until you click **Open camera**.")
        else:
            cam = st.camera_input("Take a photo", label_visibility="collapsed")
            if cam is not None:
                image_source = cam
            if st.button("✖ Turn camera off"):
                st.session_state.camera_on = False
                st.rerun()
    with tab_upload:
        up = st.file_uploader(
            "Upload satellite / drone / phone image",
            type=["png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"],
            label_visibility="collapsed",
        )
        if up is not None:
            image_source = up

    uploaded_file = image_source

    if uploaded_file is None:
        st.markdown(" ")
        with st.container(border=True):
            st.markdown("#### 💡 Tips for best results")
            t1, t2, t3 = st.columns(3)
            with t1:
                st.markdown("**📱 Phone photos**\n\nShoot straight down at the water "
                            "surface. Avoid lens flare and strong reflections.")
            with t2:
                st.markdown("**🚁 Drone imagery**\n\nFly 20–100 m above the water. "
                            "Keep the camera nadir (pointing down).")
            with t3:
                st.markdown("**🛰️ Satellite tiles**\n\nSAR or RGB tiles around "
                            "256×256 work best. Any size is auto-resized.")
        return

    meta = extract_image_metadata(uploaded_file)
    try:
        original_image, resized_image, image_tensor = preprocess_image(uploaded_file)
    except ImageTooLargeError as e:
        st.error(str(e))
        return
    except Exception as e:
        st.error("Sorry — that file could not be read as an image. "
                 "Please try a PNG, JPG, TIFF, BMP or WebP file.")
        with st.expander("Details for troubleshooting"):
            st.code(f"{type(e).__name__}: {e}")
        return

    render_metadata_card(meta, uploaded_file)

    _INFERENCE_COOLDOWN = 5
    fkey = _file_key(uploaded_file)

    def _cooldown_ok():
        """Enforce the per-session cooldown only when we actually run a model."""
        _last = st.session_state.get("_last_inference_ts", 0.0)
        _elapsed = time.time() - _last
        if _elapsed < _INFERENCE_COOLDOWN:
            _wait = int(_INFERENCE_COOLDOWN - _elapsed) + 1
            st.warning(f"Please wait {_wait}s before submitting another scan.")
            return False
        return True

    # Display-resolution canvas the refinement + overlay are computed on, so the
    # highlight traces the real spill edge instead of a blocky 64px square.
    disp_img = original_image.copy()
    disp_img.thumbnail((DISPLAY_MAX, DISPLAY_MAX), Image.BILINEAR)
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
        if selected_candidate and not use_ensemble:
            model_label = f"{selected_model} · session candidate"
        # Cache the raw (small) probability map per (image, model/ensemble, mode)
        # so reruns — saving a location, nudging the threshold — reuse it instead
        # of re-running the model or tripping the cooldown.
        runtime_key = (
            tuple((name, _runtime_signature(name)) for name in models_available)
            if use_ensemble else (selected_model, _runtime_signature(selected_model))
        )
        ckey = (fkey, runtime_key, accuracy_mode)
        cache = st.session_state.get("_pred_cache")
        if cache and cache.get("key") == ckey:
            prob_small = cache["prob"]
            gate_prob = cache.get("gate", prob_small)
            agree_small = cache["agree"]
            inference_ms = cache["ms"]
        else:
            if not _cooldown_ok():
                return
            with st.spinner("Analyzing image…"):
                try:
                    t0 = time.time()
                    if use_ensemble:
                        models = [get_runtime_model(n) for n in models_available]
                        prob_small, agree_small = det.predict_ensemble(
                            models, image_tensor, tta_level=tta_level)
                        gate_prob = prob_small
                    else:
                        model = get_runtime_model(selected_model)
                        if model is None:
                            if selected_model in MODEL_REMOTE_GDRIVE:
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
        confirmation_threshold = (
            float(selected_candidate["confirmation_threshold"])
            if selected_candidate and not use_ensemble
            else (
                float(
                    (results or {}).get(selected_model, {}).get(
                        "confirmation_threshold"
                    )
                )
                if not use_ensemble
                and (results or {}).get(selected_model, {}).get(
                    "confirmation_threshold"
                ) is not None
                else None
            )
        )
        decision = det.decide_detection(
            gate_prob,
            prob_full,
            threshold,
            agreement=agree_full,
            confirmation_threshold=confirmation_threshold,
        )
        status = decision["status"]
        mask_bool = decision["mask"]
        info = decision["info"]

        oil_percentage = info["coverage_pct"]
        max_conf = info["max_confidence"]
        confirmed = status == det.CONFIRMED_OIL
        has_oil = confirmed
        sev_label, sev_color, sev_class, sev_desc, _ = \
            _status_presentation(status, oil_percentage)

        if confirmed:
            st.markdown(
                f"""<div class="{sev_class}">
                <div style="display:flex; align-items:center; justify-content:space-between;
                            flex-wrap:wrap; gap:1rem;">
                    <div>
                        <div style="font-size:.78rem; letter-spacing:.1em; opacity:.75;">SEVERITY</div>
                        <div style="font-size:1.6rem; font-weight:700; color:{sev_color};">{sev_label}</div>
                        <div style="margin-top:6px;">{sev_desc}</div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-size:.78rem; letter-spacing:.1em; opacity:.75;">OIL COVERAGE</div>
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
                                       status=status)

        # Incident summary. For a confirmed detection these are oil measurements;
        # otherwise they are clearly framed as unverified diagnostics.
        if confirmed:
            m1, m2, m3, m4 = st.columns(4)
            with m1: st.metric("Oil coverage", f"{info['coverage_pct']:.1f}%")
            with m2: st.metric("Distinct slicks", f"{info['n_slicks']}")
            with m3: st.metric("Largest slick", f"{info['largest_pct']:.1f}%")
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
            d_cov = decision["candidate_cov"] * 100.0
            m1, m2, m3 = st.columns(3)
            with m1: st.metric("Peak model confidence", f"{decision['max_prob']:.2f}",
                               help="Highest probability the model assigned to any pixel. "
                                    "It never reached the bar required to confirm oil.")
            with m2: st.metric("Candidate signal area", f"{d_cov:.0f}%",
                               help="Fraction of the frame the model weakly flagged. This "
                                    "is NOT a confirmed oil measurement.")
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

        with st.expander("🔬 Detailed maps", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Probability heatmap (refined)**")
                fig, ax = plt.subplots(figsize=(5, 5), facecolor="#0E1117")
                ax.set_facecolor("#0E1117")
                im = ax.imshow(prob_full, cmap='inferno', vmin=0, vmax=1)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                st.pyplot(fig); plt.close(fig)
            with c2:
                st.markdown("**Detected area (binary mask)**")
                fig, ax = plt.subplots(figsize=(5, 5), facecolor="#0E1117")
                ax.set_facecolor("#0E1117")
                ax.imshow(mask_bool, cmap='Reds', vmin=0, vmax=1)
                ax.axis('off')
                st.pyplot(fig); plt.close(fig)

        report_txt = _build_text_report(info, meta, model_label, sev_label,
                                        accuracy_mode, threshold,
                                        status=status, reason=decision["reason"],
                                        max_prob=decision["max_prob"])
        fname_tag = sev_label.lower().replace(" ", "_")
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "📥  Download report (PNG)", data=report_bytes,
                file_name=f"spillscan_{model_label.replace(' ','_').replace('·','')}_{fname_tag}.png",
                mime="image/png", type="primary", use_container_width=True,
            )
        with d2:
            st.download_button(
                "📄  Download report (text)", data=report_txt,
                file_name=f"spillscan_{fname_tag}_report.txt",
                mime="text/plain", use_container_width=True,
            )

        # Only surface the "report this spill" hotlines for a CONFIRMED detection.
        if confirmed:
            render_authority_panel(sev_label)
        record_scan(sev_label, oil_percentage if confirmed else 0.0,
                    model_label, meta, report_bytes,
                    scan_key=(fkey, model_label, accuracy_mode, round(float(threshold), 3)))

    else:
        st.markdown("### Side-by-side model comparison")

        # Cache raw probabilities per (image, models) so reruns (saving a
        # location, changing the threshold) don't re-run every model again.
        ckey = (
            fkey,
            tuple((name, _runtime_signature(name)) for name in models_available),
        )
        cache = st.session_state.get("_pred_cache_cmp")
        if cache and cache.get("key") == ckey:
            raw_probs = cache["raw"]
            failed_models = cache["failed"]
        else:
            if not _cooldown_ok():
                return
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
            active = _active_candidate(name)
            decision = det.decide_detection(
                prob,
                prob_full,
                threshold,
                confirmation_threshold=(
                    float(active["confirmation_threshold"]) if active else None
                ),
            )
            status = decision["status"]
            confirmed = status == det.CONFIRMED_OIL
            pct = decision["info"]["coverage_pct"]
            label, color, css, _, _ = _status_presentation(status, pct)
            all_predictions[name] = {
                'prob_full': prob_full, 'clean': decision["mask"], 'pct': pct,
                'status': status, 'confirmed': confirmed,
                'label': label, 'color': color, 'css': css,
                'cand_cov': decision["candidate_cov"] * 100.0,
            }

        if failed_models:
            st.warning(f"Skipped: {', '.join(failed_models)} (model unavailable or failed on this image).")

        if not all_predictions:
            st.error("No model weights could be loaded. Please run training first.")
            return

        cols = st.columns(len(all_predictions))
        for i, (name, p) in enumerate(all_predictions.items()):
            with cols[i]:
                # Show a real coverage % only for a confirmed detection.
                readout = (f"{p['pct']:.1f}% oil" if p['confirmed']
                           else "unverified")
                st.markdown(
                    f"""<div class="{p['css']}" style="text-align:center;">
                    <div style="font-size:.75rem; opacity:.7;">{name}</div>
                    <div style="font-size:1.2rem; font-weight:700; color:{p['color']};">{p['label']}</div>
                    <div style="font-size:1.05rem; font-weight:700;">{readout}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

        n = len(all_predictions)
        fig, axes = plt.subplots(2, n, figsize=(4.8 * n, 9.2), facecolor="#0E1117")
        if n == 1: axes = axes.reshape(2, 1)
        H, W = disp_arr.shape[:2]
        for i, (name, p) in enumerate(all_predictions.items()):
            for r in range(2):
                axes[r, i].set_facecolor("#0E1117"); axes[r, i].axis('off')
                axes[r, i].set_xlim(0, W); axes[r, i].set_ylim(H, 0)
            axes[0, i].imshow(p['prob_full'], cmap='inferno', vmin=0, vmax=1)
            axes[0, i].set_title(f"{name} — heatmap", color="#E8EAF0", fontsize=11)
            axes[1, i].imshow(disp_arr)
            clean = p['clean']
            if p['confirmed'] and clean.any():
                fill = np.zeros((H, W, 4), dtype=np.float32)
                fill[clean] = (1.0, 0.27, 0.0, 0.28)
                axes[1, i].imshow(fill)
                for lw, alpha, color in [(6.0, 0.16, "#FF3B30"),
                                         (3.5, 0.34, "#FFB000"),
                                         (2.0, 1.00, "#FFE600")]:
                    axes[1, i].contour(clean.astype(float), levels=[0.5],
                                       colors=[color], linewidths=lw, alpha=alpha)
                axes[1, i].set_title(f"{name} — {p['pct']:.1f}% oil",
                                     color="#FFE600", fontsize=11)
            elif p['status'] == det.INCONCLUSIVE and clean.any():
                fill = np.zeros((H, W, 4), dtype=np.float32)
                fill[clean] = (1.0, 0.65, 0.0, 0.18)
                axes[1, i].imshow(fill)
                for lw, alpha, color in [(5.0, 0.20, "#FFA502"), (2.0, 0.85, "#FFC766")]:
                    axes[1, i].contour(clean.astype(float), levels=[0.5],
                                       colors=[color], linewidths=lw, alpha=alpha)
                axes[1, i].set_title(f"{name} — unconfirmed signal",
                                     color="#FFA502", fontsize=11)
            else:
                axes[1, i].set_title(f"{name} — no clear signature",
                                     color="#7AB8FF", fontsize=11)
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

        confirmed_preds = [p for p in all_predictions.values() if p['confirmed']]
        if confirmed_preds:
            worst = max(confirmed_preds,
                        key=lambda p: SEVERITY_RANK.get(p['label'], 0))
            render_authority_panel(worst['label'])
            record_scan(worst['label'], worst['pct'], "Compare (3 models)",
                        meta, None,
                        scan_key=(fkey, "compare", tuple(models_available),
                                  round(float(threshold), 3)))
        else:
            any_inconcl = any(p['status'] == det.INCONCLUSIVE
                              for p in all_predictions.values())
            st.info("No model produced a confident oil detection on this image. "
                    + ("At least one model flagged a weak, ambiguous signal — "
                       "treat it as unverified and re-capture for a clearer read."
                       if any_inconcl else
                       "No oil-like signature stood out, but this is not a "
                       "guarantee the water is clean."))
            record_scan("INCONCLUSIVE" if any_inconcl else "CLEAR", 0.0,
                        "Compare (3 models)", meta, None,
                        scan_key=(fkey, "compare", tuple(models_available),
                                  round(float(threshold), 3)))


def page_history():
    st.markdown(
        """
        <div class="hero">
            <span class="pill">SESSION LOG</span>
            <h1>Scan History</h1>
            <p>Every image you analyse in this session is logged below with its
            severity, location and timestamp — useful for field surveys, ship
            patrols and incident reports.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    history = st.session_state.get("scan_history", [])
    if not history:
        st.info("No scans yet. Head to **Detect Oil Spill** to analyse your first image.")
        return

    geo = [h for h in history if h.get("lat") is not None and h.get("lng") is not None]
    if geo:
        try:
            import pandas as pd
            st.subheader("🗺️  Detections map")
            df = pd.DataFrame([{"lat": h["lat"], "lon": h["lng"]} for h in geo])
            st.map(df, latitude="lat", longitude="lon", size=300, zoom=2)
        except Exception:
            pass

    st.subheader(f"Recent scans · {len(history)}")
    c1, c2 = st.columns([3, 1])
    with c2:
        if st.button("🗑️  Clear history", use_container_width=True):
            st.session_state["scan_history"] = []
            st.rerun()

    try:
        import pandas as pd
        df = pd.DataFrame([{
            "When": h["ts"],
            "Severity": h["severity"],
            "Oil %": round(h["oil_pct"], 2),
            "Model": h["model"],
            "GPS": (f"{h['lat']:.4f}, {h['lng']:.4f}"
                    if h.get("lat") is not None and h.get("lng") is not None else "—"),
            "Captured": _sanitize_csv_cell(h.get("taken_at") or "—"),
            "Camera": _sanitize_csv_cell(h.get("camera") or "—"),
        } for h in history])
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "📥  Export history (CSV)",
            data=df.to_csv(index=False).encode(),
            file_name=f"spillscan_history_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
        )
    except Exception:
        for h in history:
            st.write(h)



def page_about():
    st.markdown(
        """
        <div class="hero">
            <span class="pill">ABOUT</span>
            <h1>About SpillScan</h1>
            <p>How the system works, what it can and cannot do, and how to use it
            responsibly in real-world environmental monitoring.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Methodology")
    st.markdown(
        """
        SpillScan is a **binary semantic-segmentation** pipeline. Every pixel
        of an input image is classified as **oil** or **background** by a
        convolutional neural network. Three independent architectures are
        trained on the same combined corpus so their predictions can be
        cross-checked.

        - **Input:** RGB satellite, drone or field imagery. Whole-scene
          confirmation uses the model-native 64 × 64 view; detailed mode also
          analyses overlapping 64 × 64 tiles for improved localisation.
        - **Training pipeline:** source-balanced sampling · real and synthetic
          clean-water controls · class-aware BCE and focal Tversky loss ·
          boundary and hard-negative penalties · AdamW · one-cycle/cosine
          learning-rate schedules · mixed precision on CUDA · early stopping,
          validation-threshold calibration and best-checkpoint restoration.
        - **Robustness:** synchronised flips and rotations preserve mask
          alignment; mild intensity, grayscale and noise perturbations model
          changes in illumination and sensor response.
        - **Inference:** optional 8× test-time augmentation (TTA) averages
          rotated and flipped views for more stable probability maps. Ensemble
          detections require sufficient model agreement.
        - **Quality control:** blur, contrast, exposure, glare and resolution
          checks identify images that need a better capture before interpretation.
        - **Dataset preflight:** pinned source counts, exact image/label pairing,
          mask dimensions, positive-mask presence and all UAV polygon values are
          validated before an optimizer can start. Bounded crop overhangs are
          clipped to the image canvas; corrupt or non-visible polygons are rejected.
        - **Post-processing:** morphological opening + closing and a minimum
          connected-component area filter remove small specks before the
          contour is drawn.
        """
    )

    st.subheader("Datasets")
    st.markdown(
        """
        - 🛰️  **Deep-SAR Oil Spill (SOS)** — PALSAR and Sentinel-1 SAR imagery,
          6,455 train / 1,615 held-out tiles from the versioned public Kaggle
          distribution.
        - 📡  **Kaggle `sanikakulk/oil-spill`** — mixed-sensor aerial photos,
          1,002 train / 110 test images.
        - 🚁  **Kaggle `youssefahmedd03/oil-spill`** — Roboflow UAV / drone
          imagery, 9,374 train / 181 val / 56 test, YOLO-polygon labels
          rasterised to binary masks.
        - 🌊  **Intel image classification / sea class** — independent RGB
          clean-water photographs used as negative controls in balanced runs,
          with 2,274 train and 510 held-out images from pinned version 2.

        Splits are kept **source-clean** — train, val and test never share
        official partitions — so reported scores reflect honest generalisation.
        """
    )

    results = load_results()
    if results:
        st.subheader("Current performance (held-out test set)")
        rows = []
        for name in MODEL_NAMES:
            if name in results:
                t = results[name]['test_metrics']
                rows.append({
                    "Model": name,
                    "Test IoU": f"{t['iou']:.3f}",
                    "Dice": f"{t['dice']:.3f}",
                    "Accuracy": f"{t['accuracy']:.3f}",
                    "Precision": f"{t['precision']:.3f}",
                    "Recall": f"{t['recall']:.3f}",
                })
        st.dataframe(rows, use_container_width=True, hide_index=True)

    st.subheader("⚠️  Limitations & responsible use")
    st.markdown(
        """
        <div class="alert-warn">
        <b>SpillScan is a research prototype, not a certified detection system.</b>
        Please read this before relying on a result.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        - **Not an emergency-response tool.** Always confirm a detection with
          trained responders, official monitoring agencies (e.g. EMSA, NOAA,
          national coast-guards) and ground truth before raising an alert.
        - **Image quality matters.** Strong sun glare, foam, shadows of clouds
          or vessels, very dark water, ice and certain algal blooms can look
          like oil to the model. Inspect the probability heat-map to check.
        - **Domain shift.** The model is most reliable on imagery similar to
          its training data (Sentinel-1 SAR tiles, aerial and low-altitude
          UAV photos). Underwater shots, oblique horizon photos and macro
          close-ups are out of scope.
        - **64 × 64 resolution.** Fine slicks thinner than a few pixels may be
          missed; very large frames are downsampled before inference.
        - **Confidence-gated, deliberately cautious.** The source data remain
          strongly biased toward oil-positive scenes, despite the clean-water
          controls used by the balanced pipeline. On unfamiliar scenes (clean
          water, ferries or harbours) a model can still produce an ambiguous
          signal. SpillScan reports a **confirmed detection** only when a
          decisive high-confidence region is present. Neither an unconfirmed
          signal nor no clear signature guarantees that the water is clean.
        - **Accuracy ceiling without retraining.** Confirmed-detection reliability
          is limited by the current weights. Authority-grade performance would
          require retraining on a broader, balanced dataset that includes clean
          water and oil look-alikes.
        - **No legal weight.** Predictions are statistical estimates. They
          must not be used as sole evidence for liability, insurance or
          enforcement decisions.
        """
    )

    st.subheader("Citation")
    st.code(
        """@software{spillscan_2026,
  title  = {SpillScan: Multi-model oil-spill segmentation from SAR,
            aerial and UAV imagery},
  year   = {2026},
  note   = {Research preview, v""" + APP_VERSION + """},
}""",
        language="bibtex",
    )

    st.subheader("Technology")
    st.markdown(
        """
        - **Frameworks:** PyTorch (CPU inference), Streamlit, NumPy, SciPy, Matplotlib, Plotly.
        - **Models:** U-Net style CNN (0.5 M params), DeepLabV3+ (16.6 M params),
          Hybrid CNN-Transformer (1.1 M params).
        - **Privacy:** images are processed in-memory and never stored.
        """
    )


def render_footer():
    st.markdown(
        f"""
        <div style="margin-top:3rem; padding:1.25rem 1rem;
                    border-top:1px solid #2A3142; color:#8A94A6;
                    font-size:.8rem; text-align:center;">
            <b style="color:#E8EAF0;">SpillScan</b> ·
            v{APP_VERSION} · Research preview ·
            <span style="color:#FFA502;">Not for emergency response</span> ·
            Built with PyTorch &amp; Streamlit
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    page = render_sidebar()

    if page == "Project Overview":
        page_overview()
    elif page == "Model Architectures":
        page_architectures()
    elif page == "Training Results":
        page_training_results()
    elif page == "Retrain Models":
        page_retrain()
    elif page == "Model Comparison":
        page_comparison()
    elif page == "Detect Oil Spill":
        page_predict()
    elif page == "Scan History":
        page_history()
    elif page == "About & Limitations":
        page_about()

    render_footer()


if __name__ == "__main__":
    main()
