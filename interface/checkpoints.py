"""Select and reuse the checkpoint set for a Streamlit session."""

import logging
import os

import streamlit as st

from models import get_model_for_checkpoint
from model_store import (
    MODEL_DIR, MODEL_FILES, MODEL_NAMES, is_model_available,
    load_compact_results, load_results as load_baseline_results,
    resolve_model_path, validation_rank,
)
from retraining import load_verified_checkpoint


LOGGER = logging.getLogger("spillscan")


def using_compact_models():
    return st.session_state.get("checkpoint_set") == "Full-data research run"


def load_results():
    return load_compact_results() if using_compact_models() else load_baseline_results()


@st.cache_resource
def _load_model(model_name, candidate_path=None, candidate_sha=None):
    """Only successful loads enter the process-wide model cache."""
    model_path = candidate_path or resolve_model_path(model_name)
    if model_path is None:
        raise FileNotFoundError(f"No verified checkpoint available for {model_name}")
    model, _ = load_verified_checkpoint(
        model_path, None, candidate_sha,
        model_from_state=lambda state: get_model_for_checkpoint(model_name, state),
    )
    return model


def load_model(model_name, candidate_path=None, candidate_sha=None):
    try:
        return _load_model(model_name, candidate_path, candidate_sha)
    except Exception:
        LOGGER.exception("Unable to load model %s", model_name)
        return None


def active_candidate(model_name):
    candidate = st.session_state.get("_active_candidates", {}).get(model_name)
    if not candidate:
        return None
    if not os.path.exists(candidate.get("path", "")):
        st.session_state.get("_active_candidates", {}).pop(model_name, None)
        return None
    family = st.session_state.get("checkpoint_set", "Published baseline")
    return candidate if candidate.get("checkpoint_set", "Published baseline") == family else None


def get_runtime_model(model_name):
    """Return the active session candidate, otherwise the published model."""
    candidate = active_candidate(model_name)
    if candidate:
        return load_model(model_name, candidate["path"], candidate["sha256"])
    if using_compact_models():
        path = MODEL_DIR / "compact" / MODEL_FILES[model_name]
        digest = load_results()[model_name]["checkpoint_sha256"]
        return load_model(model_name, str(path), digest)
    return load_model(model_name)


def runtime_signature(model_name):
    candidate = active_candidate(model_name)
    if candidate:
        return candidate["sha256"][:12]
    if using_compact_models():
        return load_results()[model_name]["checkpoint_sha256"][:12]
    return "published"


def checkpoint_description(names):
    """Identify the selected family and every checkpoint that contributed."""
    family = st.session_state.get("checkpoint_set", "Published baseline")
    details = []
    for name in names:
        signature = runtime_signature(name)
        if active_candidate(name):
            details.append(f"{name} session candidate {signature}")
        elif signature != "published":
            details.append(f"{name} {signature}")
        elif len(names) > 1:
            details.append(name)
    return " · ".join([family, *details])


def available_models():
    if using_compact_models():
        return [name for name in MODEL_NAMES if (MODEL_DIR / "compact" / MODEL_FILES[name]).is_file()]
    return [name for name in MODEL_NAMES if is_model_available(name)]


def get_best_model_name(results, available):
    """Prefer a bundled checkpoint with validation-calibrated operating metrics."""
    directory = MODEL_DIR / "compact" if using_compact_models() else MODEL_DIR
    local = [name for name in available if (directory / MODEL_FILES[name]).is_file()]
    choices = local or available
    if not choices:
        return None

    return max(choices, key=lambda name: validation_rank(results.get(name, {})))
