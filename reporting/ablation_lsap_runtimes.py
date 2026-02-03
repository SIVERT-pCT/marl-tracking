
import os
import sys
import inspect
import timeit

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

from tqdm import tqdm
from matplotlib import pyplot as plt
import numpy as np
from lapsolver import solve_dense
from src.utils.experiments import RLExperiment
from src.utils.eval import get_metrics_for_dataset, reject_tracks
from src.reinforcement.sampling import sample_trajectories, get_actions_from_deterministic_policy
from src.reinforcement import sampling
from src.reinforcement.models.safety import SafetyPolicyLayer
import torch
from matplotlib import pyplot as plt
from matplotlib import ticker
from matplotlib import cm
import numpy as np
from tqdm import tqdm
from pathlib import Path
import re
import os
from math import ceil

import subprocess
print((subprocess.check_output("lscpu", shell=True).strip()).decode())

if not os.path.exists("data/cost_matrices"):
    os.makedirs("data/cost_matrices")

if not os.path.exists("figures"):
    os.makedirs("figures")

def generate_cost_matrices():
    if os.path.exists("data/cost_matrices"):
        print("Cost matrices directory already exists. Skipping generation.")
        return
    
    sampling.save_cost_matrices = True

    exp = RLExperiment.from_file("experiments/multi_agent/matd3/matd3_bb_0_1_g_0_25.json")
    device = "cpu"
    phantom = "water100"

    ac, en = exp.model.load_from_config(0, device)
    safety_layer = exp.agent.safety_layer.generate_from_config()

    for events in [50, 100, 150, 200]:
        dataset = exp.dataset.load_test_from_config(phantom, events, device)
        sampling.particle_density = events
        sampling.global_counter = 0
        for idx in tqdm(range(20)): #5
            sampling.cost_matrix_dir = os.path.join("data/cost_matrices", f"p_{events}_frame_{idx}")
            env = dataset.load_environment(idx)
            episodes = sample_trajectories(env, ac, en, stochastic=False, full_rollout=True, evaluate=True, safety_layer=safety_layer)

    sampling.save_cost_matrices = False


def find_files_with_numbered_suffix(root_dir: str, particles: int, frame_id: int, pattern_prefix: str, extension=None):
    dir_path = Path(os.path.join(root_dir, f"p_{particles}_frame_{frame_id}"))
    regex_pattern = re.compile(rf"^{re.escape(pattern_prefix)}_(\d+){re.escape(extension) if extension else ''}$")

    matching_files = [
        str(file)
        for file in dir_path.rglob('*')  # Use rglob('*') to search recursively
        if file.is_file() and regex_pattern.match(file.name)
    ]
    return matching_files


generate_cost_matrices()

#True cost matrices
results = dict()
ns_true = [50, 100, 150, 200]

for particles in tqdm(ns_true):
    frame_times = []
    frame_layers = []
    for frame_id in range(20):
        m = []
        files = find_files_with_numbered_suffix("data/cost_matrices", particles, frame_id, f"cost_matrix_p_{particles}", ".npy") 
        for f in files:
            c = np.load(f)     
            if c.shape[0] > 0.95 * particles:       
                runtime = timeit.timeit(lambda: solve_dense(c), number=10)
                m += [runtime/10]

        assert len(m) > 0, "No cost matrices in directory"
        frame_times += [np.mean(m)]
        frame_layers += [len(files)]

    results[str(particles)] = (np.array(frame_times) * 1000, np.array(frame_layers))

ns_true = np.array(ns_true)


# Random cost matrices
xs = [np.random.random((500, 500)) for _ in range(10)]
ns = [50, 100, 150, 200]

t_random = []
t_random_min = []
t_random_max = []

for n in tqdm(ns):

    m = []
    for x in xs:
        x_ = x[:n,:n] 
        runtime = timeit.timeit(lambda: solve_dense(x_), number=10)
        m += [runtime/10]

    t_random += [np.mean(m)]
    t_random_min += [np.min(m)]
    t_random_max += [np.max(m)]

t_random = np.array(t_random) * 1000
t_random_min = np.array(t_random_min) * 1000
t_random_max = np.array(t_random_max) * 1000
ns = np.array(ns)

t_true = [results[str(n)][0].mean() for n in [50, 100, 150, 200]]
t_min = [results[str(n)][0].min() for n in [50, 100, 150, 200]]
t_max = [results[str(n)][0].max() for n in [50, 100, 150, 200]]

fig, ax = plt.subplots(1, 2, figsize=(8, 2.5))

colors = cm.YlGnBu(np.linspace(0.3, 0.95, 2))

ax[0].plot(ns, t_random, marker="o", color=colors[0], linestyle="--", label="random")
ax[0].fill_between(ns_true, t_random_min, t_random_max, color=colors[0], alpha=0.2)
ax[0].plot(ns_true, t_true, marker="o", color=colors[1], linestyle="--", label="policy")
ax[0].fill_between(ns_true, t_min, t_max, color=colors[1], alpha=0.1)

ax[0].set_xlabel("Number of particles (N)")
ax[0].set_ylabel("Runtime/LSAP [ms]")

ax[1].plot(ns, t_random/ns*30, marker="o", color=colors[0], linestyle="--", label="random")
ax[1].fill_between(ns_true, t_random_min/ns*30, t_random_max/ns*30, color=colors[0], alpha=0.2)
ax[1].plot(ns_true, t_true/ns_true*30, marker="o", color=colors[1], linestyle="--", label="policy")
ax[1].fill_between(ns_true, t_min/ns*30, t_max/ns*30, color=colors[1], alpha=0.1)
ax[1].set_xlabel("Number of particles (N)")
ax[1].set_ylabel(r"Appr. runtime/N [ms]")

ax[0].legend()
ax[1].legend()
plt.tight_layout()
plt.savefig("figures/runtimes_lsap.pdf")