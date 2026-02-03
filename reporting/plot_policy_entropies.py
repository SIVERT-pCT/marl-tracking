import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

from src.utils.experiments import RLExperiment
from src.utils.eval import get_metrics_for_dataset, reject_tracks
from src.reinforcement.sampling import sample_trajectories, get_actions_from_deterministic_policy
from src.reinforcement.models.safety import SafetyPolicyLayer
import torch
from matplotlib import pyplot as plt
from matplotlib import ticker
from matplotlib import cm
import numpy as np

if not os.path.exists("figures"):
    os.makedirs("figures")


run = 0
events = 200
device = "cuda" if torch.cuda.is_available() else "cpu"
phantom = "water100"
exp = RLExperiment.from_file("experiments/multi_agent/matd3/matd3_bb_g_0_75.json")

colors = cm.YlGnBu(np.linspace(0.3, 0.95, 4))
names = ["MATD3+LSA (BB)", r"MATD3+LSA BB($^\leftrightarrow_{\nu=0.1}$)", r"MATD3+LSA BB($^\leftrightarrow_{\nu=0.01}$)"]
configs = ["experiments/multi_agent/matd3/matd3_bb_g_0_75.json",
           "experiments/multi_agent/matd3/matd3_bb_0_1_g_0_25.json",
           "experiments/multi_agent/matd3/matd3_bb_0_01_g_0_25.json"]


entropies_dict = dict()
for name in names:
    entropies_dict[name] = []

fig, ax = plt.subplots(2, 3, figsize=(10, 3.5), sharex=True, sharey=True)

phantom_names = ["100 mm Water Phantom", "150 mm Water Phantom", "200 mm Water Phantom"]

bins = np.linspace(0, 5, 36)

for j, phantom in enumerate(["water100", "water150", "water200"]):
    for i, events in enumerate([150, 200]): #50, 100,
        for k, (name, config) in enumerate(zip(names, configs)):
            exp = RLExperiment.from_file(config)
            ac, en = exp.model.load_from_config(0, device)
            safety_layer = exp.agent.safety_layer.generate_from_config()
            dataset = exp.dataset.load_test_from_config(phantom, events, device)
            e = []
            for idx in range(5): #5
                env = dataset.load_environment(idx)
                episodes = sample_trajectories(env, ac, en, stochastic=False, full_rollout=True, evaluate=True, safety_layer=safety_layer)
                e += [torch.cat([e for e in episodes.data_dict["entropy"] if e != None])]
            
            e = torch.cat(e)
            entropies_dict[name] += [e.mean().item()]

            ax[i,j].hist(e.cpu().numpy(), bins=bins, color=colors[k], alpha=0.8, label=f"{name}", edgecolor="black")
            ax[i, j].set_xlim(0, 5)
            ax[i, j].set_yscale("log")
            ax[i,j].minorticks_on()


        ax[i, j].legend(prop={'size': 8}, loc='upper right' )


particle_names = [r"150 $p^+/F$", r"200 $p^+/F$"] #r"50 $p^+/F$",  r"100 $p^+/F$", 

for a, text in zip(ax[:,0], particle_names):
    a.annotate(text, xy=(0, 0.5), xytext=(-a.yaxis.labelpad - 10, 0),
                xycoords=a.yaxis.label, textcoords='offset points',
                ha='right', va='center', rotation=90, weight="bold")
    
for a, text in zip(ax[0,:], phantom_names):
    a.set_title(text, weight="bold", fontsize=10)

for a in ax[-1,:]:
    a.set_xlabel(r"Entropy $H(\pi)$ (local policy)")

plt.tight_layout()
plt.savefig("figures/policy_entropy.pdf")


for k,v in entropies_dict.items():
    print(k, np.array(v).mean(), np.array(v).std())