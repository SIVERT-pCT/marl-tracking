import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

from src.utils.experiments import CentralizedExecutionExperimentWrapper, RLExperiment, DecentralizedExecutionExperimentWrapper
from src.utils.reporting import experiment_to_table

if not os.path.exists("tables"):
    os.makedirs("tables")

experiments = [
    "experiments/multi_agent/matd3/matd3_bb_g_0_75.json",
    "experiments/multi_agent/matd3/matd3_bb_0_01_g_0_25.json",
    "experiments/multi_agent/matd3/matd3_bb_0_1_g_0_25.json",
    "experiments/multi_agent/mappo/mappo.json"
]

for experiment in experiments:
    exp = RLExperiment.from_file(experiment)
    table_path = f"tables/tab_{os.path.basename(experiment)[:-5]}.tex"
    experiment_to_table(exp, table_path)


experiment = "experiments/single_agent/default/default_rl_water.json"
exp = RLExperiment.from_file(experiment)
exp = CentralizedExecutionExperimentWrapper(exp)
table_path = f"tables/tab_centralized_{os.path.basename(experiment)[:-5]}.tex"
experiment_to_table(exp, table_path, "centralized")