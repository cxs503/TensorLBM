"""Generate plots for LBM-MCMP-2LAYER-POISEUILLE benchmark."""

import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Load results
with open('runs/mcmp_2layer_poiseuille.json', 'r') as f:
    data = json.load(f)

u_profile_sim = np.array(data['run']['u_profile'])
u_profile_ana = np.array(data['analytical']['profile'])
y = np.arange(len(u_profile_sim))

# Plot 1: Velocity profile comparison
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(u_profile_sim, y, 'b-o', label='LBM Simulation', markersize=4)
ax.plot(u_profile_ana, y, 'r--', label='Analytic (Huang et al. 2011)', linewidth=2)
ax.set_xlabel('Velocity u_x')
ax.set_ylabel('y position')
ax.set_title('Velocity Profile: LBM vs Analytic')
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.savefig('benchmarks/LBM-MCMP-2LAYER-POISEUILLE/fig_velocity_profile.png', dpi=150)
plt.close()

# Plot 2: Interface position
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(['Interface Position (Sim)', 'Interface Position (Ana)'],
       [data['run']['interface_crossing'], data['analytical']['h']],
       color=['blue', 'red'])
ax.set_ylabel('y position')
ax.set_title('Interface Position Comparison')
ax.grid(True, axis='y')
plt.tight_layout()
plt.savefig('benchmarks/LBM-MCMP-2LAYER-POISEUILLE/fig_interface.png', dpi=150)
plt.close()

# Plot 3: Spurious current
# The run.py calculates spurious_mix as max(abs(uy))
# We can plot uy profile if available, otherwise just show the value
if 'uy' in data['run']:
    uy = np.array(data['run']['uy'])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(uy, y, 'g-', label='Spurious current u_y')
    ax.set_xlabel('Velocity u_y')
    ax.set_ylabel('y position')
    ax.set_title('Spurious Current Profile')
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig('benchmarks/LBM-MCMP-2LAYER-POISEUILLE/fig_spurious.png', dpi=150)
    plt.close()
else:
    # Just show the spurious current value
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(['Spurious Current (Sim)', 'Reference'],
           [data['run']['spurious_mix'], data['comparison']['spurious_ref']],
           color=['green', 'red'])
    ax.set_ylabel('Velocity u_y')
    ax.set_title('Spurious Current Comparison')
    ax.grid(True, axis='y')
    plt.tight_layout()
    plt.savefig('benchmarks/LBM-MCMP-2LAYER-POISEUILLE/fig_spurious.png', dpi=150)
    plt.close()

print("Plots generated successfully.")
