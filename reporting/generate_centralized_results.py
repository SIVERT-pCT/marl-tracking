import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 


from src.utils.experiments import (DecentralizedExecutionExperimentWrapper, 
                                   CentralizedExecutionExperimentWrapper, 
                                   RLExperiment)

exp = RLExperiment.from_file("experiments/single_agent/default/default_rl_water.json")
exp_wrapper = CentralizedExecutionExperimentWrapper(exp)
exp_wrapper.evaluate_model("cuda")
