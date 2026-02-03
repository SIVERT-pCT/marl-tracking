import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

import pandas as pd
import numpy as np
from src.utils.experiments import RLExperiment
from matplotlib import pyplot as plt
from matplotlib import cm

if not os.path.exists("figures"):
    os.makedirs("figures")

experiments = [
    "experiments/multi_agent/matd3/nu_ablation/matd3_bb_0_0001_g_0_25.json",
    "experiments/multi_agent/matd3/nu_ablation/matd3_bb_0_001_g_0_25.json",
    "experiments/multi_agent/matd3/nu_ablation/matd3_bb_0_01_g_0_25.json",
    "experiments/multi_agent/matd3/nu_ablation/matd3_bb_0_1_g_0_25.json",
    "experiments/multi_agent/matd3/nu_ablation/matd3_bb_0_2_g_0_25.json",
    "experiments/multi_agent/matd3/nu_ablation/matd3_bb_0_5_g_0_25.json"
]

wpt = 100
nus = np.array([0.0001, 0.001, 0.01, 0.1, 0.2, 0.5])

def get_metrics_for_density(p: int):
    purities_mu = []
    efficiencies_mu = []

    for exp_config in experiments:
        exp = RLExperiment.from_file(exp_config)
        file_name_pkl = f"results_water{wpt}.pkl"
        get_file = lambda exp, wpt: f"{exp.model.model_dir}/{file_name_pkl}"
        df = pd.read_pickle(get_file(exp, wpt)).iloc[::2]
        df = df.map(lambda x: (x.mean() * 100, x.std() * 100))

        pur_mu, _ = df[str(p)]["pur_mu"]
        eff_mu, _ = df[str(p)]["eff_mu"]

        purities_mu += [pur_mu]
        efficiencies_mu += [eff_mu]

    purities_mu = np.array(purities_mu)
    efficiencies_mu = np.array(efficiencies_mu)

    return purities_mu,  efficiencies_mu

fig, ax = plt.subplots(1, 2, figsize=(8, 2.5))

colors = cm.YlGnBu(np.linspace(0.3, 0.95, 4))

for i, p in enumerate([50, 100, 150, 200]):
    purities_mu,  efficiencies_mu = get_metrics_for_density(p)
    ax[0].plot(nus, purities_mu/purities_mu[3], marker="o", color=colors[i], linestyle="--", label=rf"{p}$p^+/F$")
    ax[1].plot(nus, efficiencies_mu/efficiencies_mu[3], marker="o", color=colors[i], linestyle="--", label=rf"{p}$p^+/F$")


ax[0].set_xscale("log")
ax[0].set_xlabel(r"$\nabla_{\boldsymbol{\mathcal{C}}}^{\leftrightarrow}f(\boldsymbol{\mathcal{C}})$-scale $(\nu)$")
ax[0].set_ylabel("Normalized purity [%]")

ax[1].set_xscale("log")
ax[1].set_xlabel(r"$\nabla_{\boldsymbol{\mathcal{C}}}^{\leftrightarrow}f(\boldsymbol{\mathcal{C}})$-scale $(\nu)$")
ax[1].set_ylabel("Normalized efficiency [%]")

ax[0].legend(fontsize=8)
ax[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("figures/ablation_nu.pdf")