"""Unit + metamorphic feature tests (spec section 11)."""
import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
from crosswrite.preprocessing.views import preprocess
from crosswrite.features import extract_all, REGISTRY
from synthetic.make_synthetic import vertical_strokes, blank, noise


def _views_from_array(arr):
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        cv2.imwrite(f.name, arr)
        return preprocess(f.name)


def test_registry_has_six_families():
    fams = REGISTRY.families()
    assert set(fams) == {"geometry", "orientation", "contour", "topology",
                         "texture", "consistency"}, fams


def test_blank_image_is_invalid_not_zero_filled():
    v = _views_from_array(blank())
    assert not v.valid
    feats = extract_all(v)
    # blank -> all NaN (never silently zero-filled)
    assert all(np.isnan(x) for x in feats.values())


def test_features_finite_on_real_ink():
    v = _views_from_array(vertical_strokes(slant=0.2))
    assert v.valid
    feats = extract_all(v)
    finite = [k for k, x in feats.items() if np.isfinite(x)]
    assert len(finite) > 20, f"too few finite features: {len(finite)}"


def test_density_monotonic_in_ink():
    sparse = _views_from_array(vertical_strokes(spacing=24, width=1))
    dense = _views_from_array(vertical_strokes(spacing=6, width=3))
    fs = extract_all(sparse)["geo_ink_density"]
    fd = extract_all(dense)["geo_ink_density"]
    assert fd > fs, (fd, fs)


def test_translation_invariance_of_density():
    base = vertical_strokes()
    shifted = np.roll(base, shift=7, axis=1)
    d0 = extract_all(_views_from_array(base))["geo_ink_density"]
    d1 = extract_all(_views_from_array(shifted))["geo_ink_density"]
    # border trim makes this near-invariant
    assert abs(d0 - d1) < 0.05, (d0, d1)


def test_orientation_responds_to_slant():
    """Slant should change the dominant orientation (declared STRONG under rotate)."""
    straight = extract_all(_views_from_array(vertical_strokes(slant=0.0)))["ori_dominant"]
    slanted = extract_all(_views_from_array(vertical_strokes(slant=0.6)))["ori_dominant"]
    assert np.isfinite(straight) and np.isfinite(slanted)
    assert abs(straight - slanted) > 1e-3
