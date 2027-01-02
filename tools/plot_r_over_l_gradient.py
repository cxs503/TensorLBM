"""Plot AD vs FD gradient comparison for SUBOFF r_over_l."""

import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# Load results
with open("test_r_over_l_gradient_results.json", "r") as f:
    results = json.load(f)

ad_grad = results["ad_grad"]
fd_grad = results["fd_grad"]
rel_err = results["rel_err"]

# Plot
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(['AD', 'FD'], [ad_grad, fd_grad], color=['blue', 'orange'], alpha=0.7)
ax.set_ylabel('d(Cd)/d(r_over_l)')
ax.set_title(f'SUBOFF r_over_l Gradient Comparison (L={results["L"]}, Re={results["Re"]})')
ax.axhline(y=fd_grad, color='red', linestyle='--', label=f'FD={fd_grad:.6f}')
ax.text(0.5, ad_grad, f'AD={ad_grad:.6f}', ha='center', va='bottom')
ax.legend()
ax.grid(axis='y', alpha=0.3)

# Save
os.makedirs("artifacts", exist_ok=True)
plt.savefig("artifacts/r_over_l_gradient_comparison.png")
print("Plot saved to artifacts/r_over_l_gradient_comparison.png")
