"""Test rigid-body dynamics of the motorcycle model to ensure it matches classic bicycle behavior."""
import os
import sys
import numpy as np
import pytest
import mujoco

# Add src to path to import validation helpers
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from validate_meijaard import get_eigenvalues_at_speed, classify_modes

@pytest.mark.req("R5")
def test_bicycle_dynamics_modes():
    """
    Verify that motorcycle.xml exhibits classic bicycle dynamics:
    - A 'weave' mode (oscillatory, Im > 0)
    - A 'capsize' mode (non-oscillatory, Im ~ 0, slow real part)
    This prevents accidental corruption of the model (e.g., wrong mass, inertia, or wheel radius).
    """
    model_path = os.path.join(os.path.dirname(__file__), '..', 'mujoco_models', 'motorcycle.xml')
    assert os.path.exists(model_path), f"Model not found: {model_path}"
    
    # Test at 4.0 m/s, a speed where weave is typically oscillatory and capsize is slow
    speed = 4.0
    eigvals = get_eigenvalues_at_speed(model_path, speed)
    assert eigvals is not None, "Failed to compute eigenvalues (mjd_transitionFD failed)"
    
    modes = classify_modes(eigvals)
    weave = modes['weave']
    capsize = modes['capsize']
    
    assert weave is not None, "Weave mode not found. Model dynamics may be broken (e.g., wrong wheel radius or mass)."
    assert capsize is not None, "Capsize mode not found. Model dynamics may be broken."
    
    # Weave mode checks at 4.0 m/s:
    # Imaginary part should be between 5.0 and 10.0 rad/s (typical bicycle weave frequency)
    assert 5.0 < abs(weave.imag) < 10.0, (
        f"Weave frequency out of expected range (5.0-10.0 rad/s): got {abs(weave.imag):.2f} rad/s"
    )
    
    # Capsize mode checks:
    # Imaginary part should be ~0 (non-oscillatory)
    assert abs(capsize.imag) < 0.5, (
        f"Capsize mode should be non-oscillatory, got imaginary part: {capsize.imag:.2f}"
    )
    # Real part should be relatively small (slow mode), e.g., between -0.5 and 0.5 rad/s
    assert abs(capsize.real) < 0.5, (
        f"Capsize real part out of expected range (-0.5 to 0.5 rad/s): got {capsize.real:.2f} rad/s"
    )
