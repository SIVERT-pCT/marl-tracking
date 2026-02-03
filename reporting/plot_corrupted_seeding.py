import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

import pandas as pd
import numpy as np
import matplotlib.cm as cm
from matplotlib import pyplot as plt

def float_to_str(v):
    return str(v).replace('.', '_')


fig, ax = plt.subplots(4, 3, figsize=(9.5, 6))

colors = cm.YlGnBu(np.linspace(0.3, 0.95, 2))

for a in ax[-1]: a.set_xlabel(r'Seeding error rate $\epsilon_s$ [%]')
for a in ax[:,0]: a.set_ylabel(r'$p/\epsilon$ [%]')
for a in ax.flatten(): 
    #a.set_ylim(50, 100)
    a.set_yticks([50, 60, 70, 80, 90, 100])
    #a.set_xticks([0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20])

for j, wpt in enumerate([100, 150, 200]):
    for i, lam in enumerate([50, 100, 150, 200]):
        df = pd.read_pickle(f"data/comparison/pat_lambda_50/results_water_{wpt}.pkl")
        pur = df[str(lam)]["pur_mu"] * 100
        eff = df[str(lam)]["eff_mu"] * 100
        ax[i,j].hlines(pur.mean(), 0, 15, color='black', linestyle=":", label='p: GNN (Kortus et al.; 2025)')
        ax[i,j].hlines(eff.mean(), 0, 15, color='black', linestyle="--", linewidth=1, label=r'$\epsilon:$ GNN (Kortus et al.; 2025)')


        all_eps_s = [0, 2.5, 5, 7.5, 10, 12.5, 15]
        purities = []
        purities_min = []
        purities_max = []
        efficiencies = []   
        efficiencies_min = []
        efficiencies_max = []

        probs = []
        for eps_s in [0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15]: #0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2
            if eps_s == 0:
                df = pd.read_pickle(f"models/matd3_bb_0_1_g_0_25/results_water{wpt}.pkl")
            else:
                df = pd.read_pickle(f"models/matd3_bb_0_1_g_0_25_eps_s_{float_to_str(eps_s)}/results_water{wpt}.pkl")
            pur = df[str(lam)][f'pur_mu'] * 100
            eff = df[str(lam)][f'eff_mu'] * 100

            purities += [pur.mean()]
            purities_min += [pur.min()]
            purities_max += [pur.max()]
            efficiencies += [eff.mean()]
            efficiencies_min += [eff.min()]
            efficiencies_max += [eff.max()]

        ax[i,j].plot(all_eps_s, purities, color=colors[0], marker="o", linestyle="--", markersize=5.5, linewidth=1, label='p: MATD3-LSA(BB)')
        ax[i,j].fill_between(all_eps_s, purities_min, purities_max, linestyle="--", color=colors[0], alpha=0.2)
        ax[i,j].plot(all_eps_s, efficiencies, color=colors[1], marker="o", linestyle="--", markersize=5.5, linewidth=1, label=r'$\epsilon$: MATD3-LSA(BB)')
        ax[i,j].fill_between(all_eps_s, efficiencies_min, efficiencies_max, linestyle="--", color=colors[1], alpha=0.2)

s = fig.subplotpars
bb=[0.5, -0.00]
handles, labels = ax[0,0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', bbox_to_anchor=bb, ncol=4, frameon=True, fontsize=9)

for a, text in zip(ax[:,0], [r"50 p$^\boldsymbol{+}$/F", r"100 p$^\boldsymbol{+}$/F", 
                             r"150 p$^\boldsymbol{+}$/F", r"200 p$^\boldsymbol{+}$/F"]):
    a.annotate(text, xy=(0, 0.5), xytext=(-a.yaxis.labelpad - 10, 0),
                xycoords=a.yaxis.label, textcoords='offset points',
                ha='right', va='center', rotation=90, weight="bold")
    
for a, text in zip(ax[0,:], [r"100 mm Water Phantom", r"150 mm Water Phantom", r"200 mm Water Phantom"]):
    a.set_title(text, fontweight="bold", fontsize=10)

plt.tight_layout(rect=[0,0.05,1,1])
plt.savefig("figures/ablation_seeding.pdf")