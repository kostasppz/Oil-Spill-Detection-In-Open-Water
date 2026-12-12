"""Presentation and image acquisition. Model execution lives in the application."""

import base64
import io
from functools import lru_cache
from html import escape
from pathlib import Path

import streamlit as st


ASSETS = Path(__file__).resolve().parent
EXAMPLE_IMAGES = {
    "PALSAR satellite radar tile": "palsar-holdout-0.png",
    "Open water and shoreline": "IMG_20260608_144710_1781762774732.jpg",
    "Ferry crossing": "IMG_20260611_114400_1781762749167.jpg",
}
NAV_ICONS = {
    "Detect Oil Spill": "radar",
    "Scan History": "history",
    "Project Overview": "explore",
    "Model Architectures": "account_tree",
    "Training Results": "show_chart",
    "Model Comparison": "compare_arrows",
    "Retrain Models": "tune",
    "About & Limitations": "info",
}


@lru_cache(maxsize=1)
def _theme():
    css = (ASSETS / "theme.css").read_text(encoding="utf-8")
    photo = base64.b64encode((ASSETS / "coastal-water.webp").read_bytes()).decode("ascii")
    return f"<style>:root{{--coastal-image:url(data:image/webp;base64,{photo})}}{css}</style>"


def apply_theme():
    st.markdown(_theme(), unsafe_allow_html=True)


def page_heading(title, description, *, photograph=False):
    style = "hero" if photograph else "page-heading"
    st.markdown(
        f'<header class="{style}"><div><h1>{escape(title)}</h1>'
        f'<p>{escape(description)}</p></div></header>',
        unsafe_allow_html=True,
    )


def sidebar_navigation(version, show_compact):
    if "_goto" in st.session_state:
        target = st.session_state.pop("_goto")
        if target in NAV_ICONS:
            st.session_state["_nav"] = target

    with st.sidebar:
        st.markdown(
            '<div class="wordmark"><span class="brand-symbol" aria-hidden="true"></span>'
            'SpillScan</div>',
            unsafe_allow_html=True,
        )
        st.caption("Marine imagery research")
        st.divider()
        page = st.radio(
            "Workspace navigation",
            list(NAV_ICONS),
            format_func=lambda name: f":material/{NAV_ICONS[name]}:  {name}",
            key="_nav",
            label_visibility="collapsed",
        )
        st.divider()
        if show_compact:
            st.selectbox(
                "Checkpoint set", ["Full-data research run", "Published baseline"],
                key="checkpoint_set",
                help="Switch the detector and research pages between the archived models and the compact full-data experiment.",
            )
        active = st.session_state.get("_active_candidates", {})
        family = st.session_state.get("checkpoint_set", "Published baseline")
        active_names = [name for name, run in active.items()
                        if run.get("checkpoint_set", "Published baseline") == family]
        if active_names:
            st.caption("Session checkpoints · " + ", ".join(active_names))
        st.caption(f"Research edition · v{version}")
    return page


def navigate_button(label, target, **kwargs):
    if st.button(label, **kwargs):
        st.session_state["_goto"] = target
        st.rerun()


def choose_image(max_upload_mb):
    """Render exactly one active source, avoiding stale file/camera precedence."""
    st.subheader("Source image")
    source = st.segmented_control(
        "Image source", ["Upload", "Camera", "Examples"],
        default="Upload", key="image_source", required=True, label_visibility="collapsed",
    )
    if source == "Camera":
        st.caption("Point the camera down at the water surface. Keep glare and the horizon out of the frame.")
        return st.camera_input("Take a photograph")
    if source == "Examples":
        name = st.selectbox("Example image", list(EXAMPLE_IMAGES))
        filename = EXAMPLE_IMAGES[name]
        if filename == "palsar-holdout-0.png":
            st.caption(
                "Labelled satellite demonstration from the Deep-SAR SOS held-out partition. "
                "The detector receives only the original radar tile. "
                "Image by BitsandLayers, `dataset/test/palsar/image/0.png`, used unmodified. "
                "[Dataset v1](https://www.kaggle.com/datasets/bitsandlayers/sar-oil-spill-segmentation-dataset-sos/versions/1) · "
                "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)"
            )
        else:
            st.caption("This project photograph is a clean-water control for checking false alarms.")
        data = (ASSETS.parent / "attached_assets" / filename).read_bytes()
        image = io.BytesIO(data)
        image.name = filename
        image.size = len(data)
        return image

    return st.file_uploader(
        "Choose a satellite tile, drone image or water-surface photograph",
        type=["png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"],
        max_upload_size=max_upload_mb, key="detector_upload",
        help="Use a rendered radar tile or an RGB image. Images are analysed in this session.",
    )


def footer(version):
    st.markdown(
        f'<footer class="footer"><strong>SpillScan · {escape(version)}</strong>'
        '<span>Oil-spill segmentation research</span></footer>',
        unsafe_allow_html=True,
    )


def set_page_metadata(description):
    """Update document metadata when the workbench is mounted."""
    import json

    tags = {
        "name": {
            "description": description,
            "robots": "index, follow",
            "twitter:card": "summary_large_image",
        },
        "property": {
            "og:title": "SpillScan — Oil Spill Segmentation Research",
            "og:description": description,
            "og:type": "website",
        },
    }
    st.html(
        """
        <script>
        (() => {
          let doc = document;
          try { doc = window.parent.document; } catch {}
          const tags = """ + json.dumps(tags) + """;
          for (const [attribute, values] of Object.entries(tags)) {
            for (const [key, content] of Object.entries(values)) {
              let tag = doc.head.querySelector(`meta[${attribute}="${key}"]`);
              if (!tag) {
                tag = doc.createElement("meta");
                tag.setAttribute(attribute, key);
                doc.head.appendChild(tag);
              }
              tag.content = content;
            }
          }
          let canonical = doc.head.querySelector('link[rel="canonical"]');
          if (!canonical) {
            canonical = doc.createElement("link");
            canonical.rel = "canonical";
            doc.head.appendChild(canonical);
          }
          canonical.href = doc.location.origin + "/";
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )
