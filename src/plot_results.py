"""Generate publication-quality figures from audit data.
Usage: python src/plot_results.py [--output-dir figures]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Scientific style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})

# Color palette (colorblind-friendly)
COLORS = {
    'pd': '#2ca02c',
    'sac': '#1f77b4',
    'snn': '#ff7f0e',
    'shield_on': '#9467bd',
}

def load_latest_audit(glob_pattern):
    """Load the most recent audit file matching the pattern."""
    files = sorted(Path('audit').glob(glob_pattern))
    if not files:
        return None
    with open(files[-1]) as f:
        return json.load(f)

def plot_policy_comparison(output_dir):
    """Figure 1: Policy comparison (falls, reward, intervention rate)."""
    data = load_latest_audit('phase2_comparison_*.json')
    if not data:
        print("⚠ No phase2 data found")
        return
    
    results = data.get('results', [])
    
    policies = ['PD', 'SAC', 'SNN']
    fall_rates_off = []
    fall_rates_on = []
    intervention_rates = []
    rewards = []
    
    for pol in policies:
        off = next((r for r in results if r['controller'] == pol and not r['shield']), None)
        on = next((r for r in results if r['controller'] == pol and r['shield']), None)
        
        if off and on:
            fall_rates_off.append(off['fall_rate'] * 100)
            fall_rates_on.append(on['fall_rate'] * 100)
            intervention_rates.append(on['intervention_rate'] * 100)
            rewards.append(on['mean_reward'])
    
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    
    # Fall rate without shield
    bars = axes[0].bar(policies, fall_rates_off, color=[COLORS['pd'], COLORS['sac'], COLORS['snn']], 
                       edgecolor='black', linewidth=0.5)
    axes[0].set_ylabel('Fall Rate (%)')
    axes[0].set_title('Without STL Shield')
    axes[0].set_ylim(0, 100)
    for bar, val in zip(bars, fall_rates_off):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 2, f'{val:.0f}%', 
                     ha='center', va='bottom', fontweight='bold')
    
    # Fall rate with shield
    bars = axes[1].bar(policies, fall_rates_on, color=COLORS['shield_on'], 
                       edgecolor='black', linewidth=0.5)
    axes[1].set_ylabel('Fall Rate (%)')
    axes[1].set_title('With STL Shield')
    axes[1].set_ylim(0, 100)
    
    # Intervention rate
    bars = axes[2].bar(policies, intervention_rates, color=COLORS['shield_on'], 
                       edgecolor='black', linewidth=0.5)
    axes[2].set_ylabel('Intervention Rate (%)')
    axes[2].set_title('Shield Activity')
    axes[2].set_ylim(0, 70)
    for bar, val in zip(bars, intervention_rates):
        axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1, f'{val:.0f}%', 
                     ha='center', va='bottom', fontweight='bold')
    
    # Mean reward
    bars = axes[3].bar(policies, rewards, color=[COLORS['pd'], COLORS['sac'], COLORS['snn']], 
                       edgecolor='black', linewidth=0.5)
    axes[3].set_ylabel('Mean Reward')
    axes[3].set_title('Performance')
    axes[3].set_ylim(950, 1000)
    for bar, val in zip(bars, rewards):
        axes[3].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5, f'{val:.0f}', 
                     ha='center', va='bottom', fontweight='bold')
    
    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    plt.suptitle('Policy Performance: PD vs SAC vs SNN (3.5 m/s, 40 episodes)', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / 'fig1_policy_comparison.pdf')
    plt.savefig(output_dir / 'fig1_policy_comparison.png', dpi=150)
    plt.close()
    print("✓ Figure 1: policy_comparison")

def plot_roll_regime_analysis(output_dir):
    """Figure 2: R6 analysis - SNN vs PD agreement by roll regime."""
    # Load adversarial run
    adv_data = load_latest_audit('explain_snn_vs_pd_*.json')
    if not adv_data:
        print("⚠ No explain data found")
        return
    
    # Handle different result structures
    results = adv_data.get('results', {})
    
    # If results is a list, take the first element
    if isinstance(results, list):
        if not results:
            print("⚠ Empty results list")
            return
        results = results[0] if isinstance(results[0], dict) else {}
    
    # Extract gust from config or results
    gust = results.get('gust', adv_data.get('config', {}).get('gust', 0))
    
    # If nominal, try to find adversarial run
    if gust == 0:
        print("⚠ Latest explain run is nominal, searching for adversarial...")
        for f in sorted(Path('audit').glob('explain_snn_vs_pd_*.json'), reverse=True):
            with open(f) as fh:
                d = json.load(fh)
            r = d.get('results', {})
            if isinstance(r, list) and r:
                r = r[0] if isinstance(r[0], dict) else {}
            g = r.get('gust', d.get('config', {}).get('gust', 0))
            if g > 0:
                adv_data = d
                results = r
                gust = g
                break
    
    if gust == 0:
        print("⚠ No adversarial explain run found")
        return
    
    # Extract regimes - handle nested structure: results[0]["results"]["regimes"]
    regimes_dict = results.get('regimes', {})
    if not regimes_dict:
        # Try nested structure
        if isinstance(results, dict) and 'results' in results:
            regimes_dict = results['results'].get('regimes', {})
    if not regimes_dict:
        # Try results list structure
        if isinstance(adv_data.get('results'), list) and adv_data['results']:
            inner = adv_data['results'][0]
            if isinstance(inner, dict) and 'results' in inner:
                regimes_dict = inner['results'].get('regimes', {})
    if not regimes_dict:
        print("⚠ No regimes data found")
        print(f"  results structure: {type(results)}")
        return
    
    regimes = ['stable (<0.1 rad)', 'moderate (0.1-0.3 rad)', 'critical (>=0.3 rad)']
    regime_labels = ['Stable\n(<0.1 rad)', 'Moderate\n(0.1-0.3 rad)', 'Critical\n(≥0.3 rad)']
    
    mae_vals = [regimes_dict.get(r, {}).get('steer_mae', 0) for r in regimes]
    corr_vals = [regimes_dict.get(r, {}).get('steer_corr', 0) for r in regimes]
    sign_vals = [regimes_dict.get(r, {}).get('sign_agreement', 0) for r in regimes]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    x = np.arange(len(regime_labels))
    
    # MAE
    bars = axes[0].bar(x, mae_vals, color=COLORS['snn'], edgecolor='black', linewidth=0.5)
    axes[0].set_ylabel('Steering MAE')
    axes[0].set_title('SNN vs PD: Action Error')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(regime_labels)
    for bar, val in zip(bars, mae_vals):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02, f'{val:.3f}', 
                     ha='center', va='bottom', fontweight='bold')
    
    # Correlation
    colors_corr = [COLORS['pd'] if c > 0.5 else COLORS['snn'] if c > 0 else '#d62728' for c in corr_vals]
    bars = axes[1].bar(x, corr_vals, color=colors_corr, edgecolor='black', linewidth=0.5)
    axes[1].set_ylabel('Pearson Correlation')
    axes[1].set_title('SNN vs PD: Action Correlation')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(regime_labels)
    axes[1].set_ylim(-0.2, 1.1)
    axes[1].axhline(y=0, color='black', linewidth=0.5)
    for bar, val in zip(bars, corr_vals):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.05 if val >= 0 else bar.get_height() - 0.05, 
                     f'{val:.2f}', ha='center', va='bottom' if val >= 0 else 'top', fontweight='bold')
    
    # Sign agreement
    bars = axes[2].bar(x, sign_vals, color=COLORS['snn'], edgecolor='black', linewidth=0.5)
    axes[2].set_ylabel('Sign Agreement')
    axes[2].set_title('SNN vs PD: Same Direction')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(regime_labels)
    axes[2].set_ylim(0, 1.1)
    for bar, val in zip(bars, sign_vals):
        axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02, f'{val:.0%}', 
                     ha='center', va='bottom', fontweight='bold')
    
    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    gust_val = results.get('gust', 0)
    plt.suptitle(f'R6 Analysis: SNN/PD Agreement by Roll Regime (gust={gust_val:.0f} N·m, {results.get("falls",0)}/{results.get("episodes",0)} falls)', 
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / 'fig2_roll_regime_analysis.pdf')
    plt.savefig(output_dir / 'fig2_roll_regime_analysis.png', dpi=150)
    plt.close()
    print("✓ Figure 2: roll_regime_analysis")

def plot_falsification_results(output_dir):
    """Figure 3: Falsification results across different runs."""
    # Collect all falsify runs
    falsify_files = sorted(Path('audit').glob('falsify_*.json'))
    if not falsify_files:
        print("⚠ No falsify data found")
        return
    
    # Extract SNN results from each run
    snn_falls_off = []
    snn_intervention_on = []
    run_labels = []
    
    for f in falsify_files:
        with open(f) as fh:
            data = json.load(fh)
        results_list = data.get('results', [])
        if not results_list:
            continue
        
        # Get the nested results
        inner_results = results_list[0].get('results', []) if isinstance(results_list[0], dict) else results_list
        
        snn_off = next((r for r in inner_results if r.get('policy') == 'snn' and not r.get('shield')), None)
        snn_on = next((r for r in inner_results if r.get('policy') == 'snn' and r.get('shield')), None)
        
        if snn_off and snn_on:
            snn_falls_off.append(snn_off.get('falls_found', 0))
            snn_intervention_on.append(snn_on.get('intervention_rate', 0) * 100)
            # Use timestamp as label
            ts = data.get('metadata', {}).get('timestamp_utc', '')
            run_labels.append(ts[11:16] if ts else str(len(run_labels)))
    
    if not snn_falls_off:
        print("⚠ No SNN falsification data found")
        return
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    x = np.arange(len(run_labels))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, snn_falls_off, width, label='Falls (no shield)', 
                   color=COLORS['snn'], edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, snn_intervention_on, width, label='Intervention rate (with shield)', 
                   color=COLORS['shield_on'], edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('Run (timestamp)')
    ax.set_ylabel('Count / Rate (%)')
    ax.set_title('SNN Robustness Under Adversarial Falsification (80 N·m gusts)')
    ax.set_xticks(x)
    ax.set_xticklabels(run_labels, rotation=45, ha='right')
    ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'fig3_falsification_evolution.pdf')
    plt.savefig(output_dir / 'fig3_falsification_evolution.png', dpi=150)
    plt.close()
    print("✓ Figure 3: falsification_evolution")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-dir', type=str, default='figures')
    args = ap.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    print("Generating publication-quality figures from audit data...")
    
    plot_policy_comparison(output_dir)
    plot_roll_regime_analysis(output_dir)
    plot_falsification_results(output_dir)
    
    print(f"\n✓ Figures saved to {output_dir}/")
    print("  - fig1_policy_comparison.pdf/png")
    print("  - fig2_roll_regime_analysis.pdf/png")
    print("  - fig3_falsification_evolution.pdf/png")

if __name__ == '__main__':
    main()
