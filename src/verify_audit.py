"""Verify audit results against expected_results.json.
Fails if:
- Audit files are missing
- Falls differ by more than tolerance
- Intervention rates differ by more than tolerance
Usage: python src/verify_audit.py
"""
import json
import sys
from pathlib import Path

def load_latest(pattern):
    """Load the most recent audit file matching the pattern."""
    files = sorted(Path('audit').glob(pattern))
    if not files:
        return None
    with open(files[-1]) as f:
        return json.load(f)

def verify_phase2(expected, actual):
    """Compare phase2_comparison results field by field."""
    errors = []
    exp_results = expected.get('phase2_comparison', {}).get('results', {})
    
    # actual results is a list of dicts with 'controller' and 'shield'
    for item in actual.get('results', []):
        pol = item.get('controller', '').upper()
        shield = 'ON' if item.get('shield') else 'OFF'
        key = f"{pol}_shield_{shield}"
        
        if key in exp_results:
            exp = exp_results[key]
            # Falls: allow ±2 tolerance (small sample variation)
            if abs(item.get('falls', 0) - exp['falls']) > 2:
                errors.append(f"{key}: expected {exp['falls']} falls (±2), got {item.get('falls')}")
            # Intervention rate: allow ±0.05 tolerance
            if abs(item.get('intervention_rate', 0) - exp['intervention_rate']) > 0.05:
                errors.append(f"{key}: expected {exp['intervention_rate']:.2f} intervention (±0.05), got {item.get('intervention_rate', 0):.2f}")
        else:
            errors.append(f"{key}: not found in expected_results.json")
    
    return errors

def verify_falsify(expected, actual):
    """Compare falsify results field by field."""
    errors = []
    exp_results = expected.get('falsify', {}).get('results', {})
    
    # actual results is nested: results[0]['results'] or direct list
    inner = actual.get('results', [])
    if inner and isinstance(inner[0], dict) and 'results' in inner[0]:
        inner = inner[0]['results']
        
    for item in inner:
        pol = item.get('policy', '').lower()
        shield = 'ON' if item.get('shield') else 'OFF'
        key = f"{pol}_shield_{shield}"
        
        if key in exp_results:
            exp = exp_results[key]
            # Falls: allow ±5 tolerance (stochastic search)
            if abs(item.get('falls_found', 0) - exp['falls']) > 5:
                errors.append(f"{key}: expected {exp['falls']} falls (±5), got {item.get('falls_found')}")
            # Intervention rate: allow ±0.05 tolerance
            if abs(item.get('intervention_rate', 0) - exp['intervention_rate']) > 0.05:
                errors.append(f"{key}: expected {exp['intervention_rate']:.2f} intervention (±0.05), got {item.get('intervention_rate', 0):.2f}")
        else:
            errors.append(f"{key}: not found in expected_results.json")
    
    return errors

def main():
    # Load expected results
    expected_path = Path('audit/expected_results.json')
    if not expected_path.exists():
        print(f"❌ FAIL: {expected_path} not found")
        sys.exit(1)
    
    with open(expected_path) as f:
        expected = json.load(f)
    
    # Load actual audit files
    p2 = load_latest('phase2_comparison_*.json')
    falsify = load_latest('falsify_*.json')
    
    if not p2:
        print("❌ FAIL: No phase2_comparison_*.json found in audit/")
        sys.exit(1)
    
    if not falsify:
        print("❌ FAIL: No falsify_*.json found in audit/")
        sys.exit(1)
    
    # Verify
    all_errors = []
    all_errors.extend(verify_phase2(expected, p2))
    all_errors.extend(verify_falsify(expected, falsify))
    
    if all_errors:
        print("❌ VERIFICATION FAILED:")
        for e in all_errors:
            print(f"  - {e}")
        sys.exit(1)
    else:
        print("✅ All audit results match expected values within tolerance.")
        sys.exit(0)

if __name__ == '__main__':
    main()
