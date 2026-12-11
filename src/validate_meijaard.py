"""Validate the motorcycle.xml model dynamics using MuJoCo linearization.
Analyzes eigenvalues of the linearized system around straight-running equilibrium
to identify classic bicycle modes: 'weave' (oscillatory) and 'capsize' (non-oscillatory).
"""
import json
import os
import sys

import mujoco
import numpy as np

def get_eigenvalues_at_speed(model_path, speed, dt=0.001):
    """Linearize MuJoCo model around straight-running equilibrium at given speed."""
    model = mujoco.MjModel.from_xml_path(model_path)
    model.opt.timestep = dt
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    data = mujoco.MjData(model)
    
    mujoco.mj_resetData(model, data)
    
    data.qvel[0] = speed
    
    r_wheel = 0.30
    omega = speed / r_wheel
    
    rear_jnt_id = model.joint('rear_spin').id
    front_jnt_id = model.joint('front_spin').id
    
    data.qvel[model.jnt_dofadr[rear_jnt_id]] = omega
    data.qvel[model.jnt_dofadr[front_jnt_id]] = omega
    
    mujoco.mj_forward(model, data)
    
    nv = model.nv
    A_d = np.zeros((2 * nv, 2 * nv))
    B_d = np.zeros((2 * nv, model.nu))
    
    try:
        mujoco.mjd_transitionFD(model, data, 1e-6, True, A_d, B_d, None, None)
    except Exception as e:
        print(f"  Warning: mjd_transitionFD failed at {speed} m/s: {e}")
        return None
    
    eigvals_d = np.linalg.eigvals(A_d)
    eigvals_c = np.log(eigvals_d + 1e-12) / dt
    
    return eigvals_c

def classify_modes(eigvals):
    """Classify eigenvalues into capsize and weave modes, ignoring high-frequency contact modes."""
    weave = None
    capsize = None
    
    # Filter: keep only low-frequency rigid body dynamics (|Re| < 10, |Im| < 50)
    physical_eigvals = [ev for ev in eigvals if abs(ev.real) < 10.0 and abs(ev.imag) < 50.0]
    
    sorted_eigvals = sorted(physical_eigvals, key=lambda x: abs(x.imag), reverse=True)
    
    for ev in sorted_eigvals:
        # Weave mode: complex conjugate pair with 1.0 < |Im| < 50 rad/s
        if 1.0 < abs(ev.imag) < 50.0:
            if weave is None:
                weave = ev
        # Capsize mode: real eigenvalue (|Im| < 0.5) closest to zero
        elif abs(ev.imag) < 0.5:
            if abs(ev.real) > 1e-4:
                if capsize is None or abs(ev.real) < abs(capsize.real):
                    capsize = ev
                
    return {'weave': weave, 'capsize': capsize}

def validate_model(model_path, output_path=None):
    speeds = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    results = []
    
    print(f"Validating dynamics of: {model_path}")
    print(f"{'Speed':<8} {'Mode':<10} {'Re (rad/s)':<15} {'Im (rad/s)':<15} {'Stability':<10}")
    print("-" * 65)
    
    for speed in speeds:
        eigvals = get_eigenvalues_at_speed(model_path, speed)
        if eigvals is None:
            continue
            
        modes = classify_modes(eigvals)
        result = {'speed': float(speed), 'modes': {}}
        
        weave = modes['weave']
        capsize = modes['capsize']
        
        if weave:
            stability = "STABLE" if weave.real < 0 else "UNSTABLE"
            print(f"{speed:<8.1f} {'weave':<10} {weave.real:<15.4f} {weave.imag:<15.4f} {stability:<10}")
            result['modes']['weave'] = {'re': float(weave.real), 'im': float(weave.imag), 'stable': bool(weave.real < 0)}
            
        if capsize:
            stability = "STABLE" if capsize.real < 0 else "UNSTABLE"
            print(f"{speed:<8.1f} {'capsize':<10} {capsize.real:<15.4f} {capsize.imag:<15.4f} {stability:<10}")
            result['modes']['capsize'] = {'re': float(capsize.real), 'im': float(capsize.imag), 'stable': bool(capsize.real < 0)}
            
        results.append(result)
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump({'model': model_path, 'speeds': speeds, 'results': results}, f, indent=2)
        print(f"\n✓ Results saved to {output_path}")
    
    return results

def main():
    model_path = 'mujoco_models/motorcycle.xml'
    output_path = 'audit/motorcycle_dynamics_validation.json'
    
    if not os.path.exists(model_path):
        print(f"✗ Model not found: {model_path}")
        sys.exit(1)
    
    validate_model(model_path, output_path)

if __name__ == '__main__':
    main()
