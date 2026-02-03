import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

if not os.path.exists("figures"):
    os.makedirs("figures")

from matplotlib import pyplot as plt
import numpy as np
from itertools import combinations, product
from scipy.stats import ttest_ind

import matplotlib as mpl
from src.similarity.viz import plot_boxes, plot_similarities


S = np.zeros((10, 10))
np.fill_diagonal(S, np.inf)

names = ["experiments/single_agent/default/default_rl_water.json",
         "experiments/multi_agent/matd3/matd3_bb_0_1_g_0_25.json"]

runs = [0, 1, 2, 3, 4]

filepath = "models/_functional_similarities"

for c_tuple in combinations(enumerate(product(names, runs)), 2):
    i, c0 = c_tuple[0]
    j, c1 = c_tuple[1]

    config_name_0 = os.path.split(c0[0])[-1][:-5]
    config_name_1 = os.path.split(c1[0])[-1][:-5]

    file_path = os.path.join(filepath, f"{config_name_0}_{c0[1]}_{config_name_1}_{c1[1]}.npy")
    d_minmax = np.load(file_path)
    
    S[i,j] = d_minmax.mean()
    S[j,i] = d_minmax.mean()


fig, ax = plt.subplots(1, 2, figsize=(7, 3))
plot_similarities(S, ax[0])
groups = plot_boxes(S, ax[1])

plt.tight_layout(pad=2.5)
plt.savefig("figures/similarities.pdf")

print((groups["PPO+LSA"] - groups["MATD3+LSA"]).mean())
print(ttest_ind(groups["PPO+LSA"], groups["MATD3+LSA"], equal_var=False, alternative="greater", permutations=100).pvalue)


def load_all_d_minmax_values(names):
    all_d_minmax = []
    for c_tuple in combinations(enumerate(product(names, runs)), 2):
        i, c0 = c_tuple[0]
        j, c1 = c_tuple[1]

        config_name_0 = os.path.split(c0[0])[-1][:-5]
        config_name_1 = os.path.split(c1[0])[-1][:-5]

        file_path = os.path.join(filepath, f"{config_name_0}_{c0[1]}_{config_name_1}_{c1[1]}.npy")
        d_minmax = np.load(file_path)
        all_d_minmax += [d_minmax]

    return np.concatenate(all_d_minmax)



fig, ax = plt.subplots(1, 1)
plt.hist(load_all_d_minmax_values(names),      density=True, bins=50, alpha=0.8, color=(0.03137254901960784, 0.25098039215686274, 0.5058823529411764, 1.0), edgecolor="black")
plt.hist(load_all_d_minmax_values([names[0]]), density=True, bins=50, alpha=0.8, color=(0.7191695501730104, 0.8901345636293734, 0.7366243752402922, 1.0), edgecolor="black")
plt.hist(load_all_d_minmax_values([names[1]]), density=True, bins=50, alpha=0.8, color=(0.9686274509803922, 0.9882352941176471, 0.9411764705882353, 1.0), edgecolor="black")

plt.ylabel("Fraction of readout frames")
plt.xlabel("Prediction instability [%]")

plt.gcf().set_size_inches(6, 2.5)

plt.legend(["Mixed", "PPO+LSA", "MATD3+LSA"])
plt.tight_layout()
plt.savefig("figures/similarities_dist.pdf")