#!/usr/bin/env python3
"""Plot the SNN vs MLP hardware trade-off (Ops vs Latency)."""
import json
import matplotlib.pyplot as plt

with open('audit/snn_mlp_comparison.json') as f:
    data = json.load(f)

mlp_ops = data['mlp_full_ops_per_step']
snn_ops = data['snn_estimated_ops_upper_bound']
mlp_lat = data['mlp_latency_us']['avg_latency_with_reset_us']
snn_lat = data['snn_latency_us']['avg_latency_with_reset_us']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Plot 1: Synaptic Operations (Lower is better for energy)
bars1 = ax1.bar(['MLP (Dense)', 'SNN (Sparse)'], [mlp_ops, snn_ops], color=['#ff5d5d', '#3ddc84'], edgecolor='white')
ax1.set_ylabel('Operations per forward pass')
ax1.set_title('Energy Efficiency (Lower is better)')
for bar in bars1:
    height = bar.get_height()
    ax1.annotate(f'{int(height):,}', xy=(bar.get_x() + bar.get_width() / 2, height),
                 xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontweight='bold')

# Plot 2: Inference Latency on CPU (Lower is better for speed)
bars2 = ax2.bar(['MLP (Dense)', 'SNN (Sparse)'], [mlp_lat, snn_lat], color=['#ff5d5d', '#3ddc84'], edgecolor='white')
ax2.set_ylabel('Latency on CPU (μs)')
ax2.set_title('CPU Speed (Lower is better)')
for bar in bars2:
    height = bar.get_height()
    ax2.annotate(f'{height:.1f} μs', xy=(bar.get_x() + bar.get_width() / 2, height),
                 xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontweight='bold')

plt.suptitle(f'SNN vs MLP Trade-off\nSNN: {data["sparsity_vs_mlp"]*100:.1f}% fewer ops, but {snn_lat/mlp_lat:.1f}x slower on CPU', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('docs/snn_mlp_tradeoff.png', dpi=150, bbox_inches='tight')
print("✓ Plot saved to docs/snn_mlp_tradeoff.png")
