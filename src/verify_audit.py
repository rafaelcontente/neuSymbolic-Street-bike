"""Verify audit results against expected_results.json.
Fails if:
- Audit files are missing
- Falls differ by more than 3 standard deviations of the expected binomial distribution
- Intervention rates differ by more than 0.05 tolerance
Usage: python src/verify_audit.py
"""
import json
import math
import sys
from pathlib import Path

def load_latest(pattern):
    """Load the most recent audit file matching the pattern."""
    files = sorted(Path('audit').glob(pattern))
    if not files:
        return None
    with open(files[-1]) as f:
        return json.load(f)

def get_binomial_tolerance(expected_falls, n_trials=200):
    """Calculate 3-sigma tolerance for binomial distribution."""
    if n_trials == 0:
        return 2 # Default minimum tolerance
    p = expected_falls / n_trials
    # Standard deviation of binomial distribution
    sigma = math.sqrt(n_trials * p * (1 - p))
    # 3-sigma tolerance, minimum of 2 to handle edge cases cleanly
    return max(2, int(math.ceil(3 * sigma)))

def verify_phase2(expected, actual):
    """Compare phase2_comparison results field by field."""
    errors = []
    exp_results = expected.get('phase2_comparison', {}).get('results', {})
    
    for item in actual.get('results', []):
        pol = item.get('controller', '').upper()
        shield = 'ON' if item.get('shield') else 'OFF'
        key = f"{pol}_shield_{shield}"
        
        if key in exp_results:
            exp = exp_results[key]
            # Phase 2 uses 40 episodes, tolerance of ±2 is reasonable
            if abs(item.get('falls', 0) - exp['falls']) > 2:
                errors.append(f"{key}: expected {exp['falls']} falls (±2), got {item.get('falls')}")
            if abs(item.get('intervention_rate', 0) - exp['intervention_rate']) > 0.05:
                errors.append(f"{key}: expected {exp['intervention_rate']:.2f} intervention (±0.05), got {item.get('intervention_rate', 0):.2f}")
        else:
            errors.append(f"{key}: not found in expected_results.json")
    
    return errors

def verify_falsify(expected, actual):
    """Compare falsify results field by field with binomial tolerance."""
    errors = []
    exp_results = expected.get('falsify', {}).get('results', {})
    
    inner = actual.get('results', [])
    if inner and isinstance(inner[0], dict) and 'results' in inner[0]:
        inner = inner[0]['results']
        
    for item in inner:
        pol = item.get('policy', '').lower()
        shield = 'ON' if item.get('shield') else 'OFF'
        key = f"{pol}_shield_{shield}"
        
        if key in exp_results:
            exp = exp_results[key]
            actual_falls = item.get('falls_found', 0)
            expected_falls = exp['falls']
            
            # Calculate statistically justified tolerance (3-sigma for N=200)
            tolerance = get_binomial_tolerance(expected_falls, n_trials=200)
            
            if abs(actual_falls - expected_falls) > tolerance:
                errors.append(f"{key}: expected {expected_falls} falls (±{tolerance} [3-sigma]), got {actual_falls}")
            
            if abs(item.get('intervention_rate', 0) - exp['intervention_rate']) > 0.05:
                errors.append(f"{key}: expected {exp['intervention_rate']:.2f} intervention (±0.05), got {item.get('intervention_rate', 0):.2f}")
        else:
            errors.append(f"{key}: not found in expected_results.json")
    
    return errors

def main():
    expected_path = Path('audit/expected_results.json')
    if not expected_path.exists():
        print(f"❌ FAIL: {expected_path} not found")
        sys.exit(1)
    
    with open(expected_path) as f:
        expected = json.load(f)
    
    p2 = load_latest('phase2_comparison_*.json')
    falsify = load_latest('falsify_*.json')
    
    if not p2:
        print("❌ FAIL: No phase2_comparison_*.json found in audit/")
        sys.exit(1)
    
    if not falsify:
        print("❌ FAIL: No falsify_*.json found in audit/")
        sys.exit(1)
    
    all_errors = []
    all_errors.extend(verify_phase2(expected, p2))
    all_errors.extend(verify_falsify(expected, falsify))
    
    if all_errors:
        print("❌ VERIFICATION FAILED:")
        for e in all_errors:
            print(f"  - {e}")
        sys.exit(1)
    else:
        print("✅ All audit results match expected values within statistically justified tolerance.")
        sys.exit(0)

if __name__ == '__main__':
    main()
