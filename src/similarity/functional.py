import torch
from typing import Tuple

from src.reinforcement.sampling import sample_trajectories
from src.reinforcement.models.safety import SafetyPolicyLayer
from src.reinforcement.environment import ParallelEnvironmentDataset
from src.utils.experiments import RLExperiment, CentralizedExecutionExperimentWrapper

class FunctionalSimilarityEstimator:
    def __init__(self, model_a: Tuple[any, any], model_b: Tuple[any, any], 
                 dataset: ParallelEnvironmentDataset) -> None:
        
        self.ac_a, self.en_a = model_a
        self.ac_b, self.en_b = model_b
        self.dataset = dataset
        self.safety_layer = SafetyPolicyLayer(1, 1)

    @staticmethod
    def from_custom(exp_a: RLExperiment, exp_b: RLExperiment, run_a: int, run_b: int, device: str):
        dataset = ParallelEnvironmentDataset("data/experiment_default_data_water/test_water100/200", device=device)
        
        model_config_a = exp_a.model if not isinstance(exp_a, CentralizedExecutionExperimentWrapper) else exp_a.base_experiment.model
        model_config_b = exp_b.model if not isinstance(exp_b, CentralizedExecutionExperimentWrapper) else exp_b.base_experiment.model
        model_a = model_config_a.load_from_config(run_a, device)
        model_b = model_config_b.load_from_config(run_b, device)
        return FunctionalSimilarityEstimator(model_a, model_b, dataset)

    def _get_error_rate(self, e1, e2):
        e = (e1.data_dict["actions"] != e2.data_dict["actions"])
        e = e.sum()/e.numel()
        return e

    def get_minmax_disagreement(self):
        d_minmax = []

        for env in self.dataset:
            episodes1 = sample_trajectories(env, self.ac_a, self.en_a, stochastic=False,
                                        full_rollout=True, evaluate=True, 
                                        safety_layer=self.safety_layer, 
                                        select_true_actions=True)

            episodes2 = sample_trajectories(env, self.ac_b, self.en_b, stochastic=False,
                                        full_rollout=True, evaluate=True, 
                                        safety_layer=self.safety_layer, 
                                        select_true_actions=True)
            
            true_episodes = sample_trajectories(env, self.ac_a, self.en_a, stochastic=False,
                                        full_rollout=True, evaluate=True, 
                                        safety_layer=self.safety_layer, 
                                        select_true_actions=True,
                                        save_true_actions=True)

            d      = self._get_error_rate(episodes1, episodes2)
            err_f1 = self._get_error_rate(episodes1, true_episodes)
            err_f2 = self._get_error_rate(episodes2, true_episodes)

            min_d = torch.abs(err_f1 - err_f2)
            max_d = torch.clip(err_f1 + err_f2, 0, 1)
            d_minmax += [(d - min_d)/(max_d - min_d)]

        d_minmax = (torch.stack(d_minmax) * 100).cpu().numpy()
        return d_minmax
