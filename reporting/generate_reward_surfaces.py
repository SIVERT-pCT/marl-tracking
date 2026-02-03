import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

from src.reward_surface.slice import generate_landscape
from src.utils.experiments import RLExperiment

for run in range(5):
    names = ["experiments/multi_agent/matd3/matd3_bb_g_0_75.json", 
             "experiments/multi_agent/matd3/matd3_bb_0_1_g_0_25.json",
             "experiments/multi_agent/matd3/matd3_bb_0_01_g_0_25.json"]

    for name in names:
        print(f"{name} {run}")
        exp = RLExperiment.from_file(name)
        XX, YY, losses, purities, efficiencies, expl_var = generate_landscape(exp, run, num_steps=25, x_range=(-1, 1), y_range=(-1, 1), 
                                                                              include_ray_dashboard=True, force_recompute=False)
        
    names = ["experiments/multi_agent/mappo/mappo.json", 
             "experiments/multi_agent/matd3/matd3_bb_0_1_g_0_25.json",
             "experiments/multi_agent/matd3/matd3_bb_0_01_g_0_25.json"]

    for name in names:
        print(f"{name} {run} - 2")
        exp = RLExperiment.from_file(name)
        XX, YY, losses, purities, efficiencies, expl_var = generate_landscape(exp, run, num_steps=25, x_range=(-3, 3), y_range=(-3, 3), 
                                                                              include_ray_dashboard=True, force_recompute=False)