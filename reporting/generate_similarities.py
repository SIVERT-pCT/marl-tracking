import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

import os
import numpy as np
from itertools import combinations, product
from matplotlib import pyplot as plt
import tqdm

from src.similarity.functional import FunctionalSimilarityEstimator
from src.utils.experiments import RLExperiment, CentralizedExecutionExperimentWrapper

filepath = "models/_functional_similarities"
if not os.path.exists(filepath):
    os.makedirs(filepath)

experiments = ["experiments/single_agent/default/default_rl_water.json",
               "experiments/multi_agent/matd3/matd3_bb_0_1_g_0_25.json"]

runs = [0, 1, 2, 3, 4]

for (config_a, run_a), (config_b, run_b) in tqdm.tqdm(list(combinations(product(experiments, runs), 2))):
    exp_a = RLExperiment.from_file(config_a)
    exp_b = RLExperiment.from_file(config_b)

    if not hasattr(exp_a.agent, "safety_layer"):
        exp_a = CentralizedExecutionExperimentWrapper(exp_a)
    
    if not hasattr(exp_b.agent, "safety_layer"):
        exp_b = CentralizedExecutionExperimentWrapper(exp_b)
        
    fse = FunctionalSimilarityEstimator.from_custom(exp_a, exp_b, run_a, run_b, "cuda:4")
    d_vals = fse.get_minmax_disagreement()

    config_name_a = os.path.split(config_a)[-1][:-5]
    config_name_b = os.path.split(config_b)[-1][:-5]

    filename = f"{config_name_a}_{run_a}_{config_name_b}_{run_b}.npy"
    np.save(os.path.join(filepath, filename), d_vals)