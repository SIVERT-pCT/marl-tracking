import os
import gc
import ray
from sklearn.decomposition import PCA
import torch
import numpy as np
from torch import nn
from itertools import compress
from typing import Optional, Tuple, List

from src.embedding.gnn import GatConvEmbedding
from src.reinforcement.models.actor_critic import PointerActorCritic
from src.utils.eval import efficiency, purity, reject_tracks, true_primary_tracks_from_graph
from src.utils.experiments import FactoredActorCriticConfigMARL, PointerActorCriticConfigMARL, RLExperiment
from src.utils.experiments import RLExperiment
from src.reward_surface.coordinates import Coordinates
from src.reward_surface.utils import load_parameter_matrix_from_checkpoints
from src.reinforcement.sampling import sample_trajectories
from src.reinforcement.algorithms.rewards import calculate_single_step_deflection_rewards


def calculate_track_deflection_rewards(env, track):
    return calculate_single_step_deflection_rewards(
        env.graph.pos[track[:-2]],
        env.graph.pos[track[1:-1]],
        env.graph.pos[track[2:]])

def evaluate_reward(actor_critic: nn.Module, exp: RLExperiment, device: str, use_safety_layer: bool = True):
    #dataset = exp.dataset.load_train_from_config(device)
    dataset = exp.dataset.load_test_from_config("water100", 100, device)
    safety_layer = exp.agent.safety_layer.generate_from_config() \
        if hasattr(exp, "agent") and hasattr(exp.agent, "safety_layer") \
        else None
    
    with torch.inference_mode():
        rewards = []
        purities = []
        efficiencies = []

        N = 50

        for i, env in enumerate(dataset):
            if i >= N:
                break

            try:
                episodes = sample_trajectories(
                    env, actor_critic, None, stochastic=safety_layer != None, full_rollout=True, 
                    evaluate=True, no_grad=True, safety_layer=safety_layer)

                true_tracks = true_primary_tracks_from_graph(env)

                r = [calculate_track_deflection_rewards(env, t) for t in episodes.trajectories if len(t) > 4]
                r = torch.cat(r)
                rewards += [r.mean().item()]

                _, mask = reject_tracks(env, episodes)
                filtered_tracks = list(compress(episodes.trajectories, mask.tolist()))

                purities += [purity(env, filtered_tracks)]
                efficiencies += [efficiency(env, true_tracks, filtered_tracks)]
            except Exception as e:
                print(e)
                pass

    if len(rewards) == 0:
        return np.inf, np.inf, np.inf
        
    return np.mean(rewards), np.mean(purities), np.mean(efficiencies)


@ray.remote(num_gpus=0.33, num_cpus=2)
def evaluate_loss_for_parameters(exp: RLExperiment, coordinates: Coordinates, a: float, b: float, use_safety_layer: bool = True):
    device = "cuda"
    # Load to cpu first since coordinates is a cpu operation 
    actor_critic, _= exp.model.generate_from_config("cpu")
    incompatible_keys = actor_critic[0].load_state_dict(coordinates(a, b), strict=False)

    for key in incompatible_keys.missing_keys:
        if any(x in key for x in ["epsilon_weight", "epsilon_bias", "div_term"]):
            continue

        raise Exception("Invalid state dict")

    assert len(incompatible_keys.unexpected_keys) == 0

    actor_critic[0] = actor_critic[0].to(device)

    return evaluate_reward(actor_critic, exp, device)

def generate_landscape(exp: RLExperiment, run: int, 
                           num_steps: int,
                           x_range: Optional[Tuple[float, float]] = None,
                           y_range: Optional[Tuple[float, float]] = None,
                           ray_visible_devices: Optional[List[int]] = None,
                           include_ray_dashboard: bool = False,
                           force_recompute: bool = False,
                           use_safety_layer: bool = True):

    save_dir = os.path.join(exp.model.model_dir, "landscape", f"run_{run}")
    if not os.path.exists(save_dir): 
        os.makedirs(save_dir)

    precomputed = True
    for file in ["v0.npy", "v1.npy"]:
        if not os.path.isfile(os.path.join(save_dir, file)):
            precomputed = False
    
    if not precomputed or force_recompute:
        print("Computing principal components ...")
        params = exp.checkpoint_writer.load_checkpoint_file(run)
        pca = PCA(2).fit(params)
        v0, v1 = pca.components_
        v0 = torch.tensor(v0)
        v1 = torch.tensor(v1)
        expl_var = pca.explained_variance_ratio_

        np.save(os.path.join(save_dir, "v0.npy"), v0)
        np.save(os.path.join(save_dir, "v1.npy"), v1)
        np.save(os.path.join(save_dir, "expl_var.npy"), expl_var)
    else:
        v0 = torch.tensor(np.load(os.path.join(save_dir, "v0.npy")))
        v1 = torch.tensor(np.load(os.path.join(save_dir, "v1.npy")))
        expl_var = torch.tensor(np.load(os.path.join(save_dir, "expl_var.npy")))


    precomputed = os.path.isfile(os.path.join(save_dir, f"loss_landscape_{x_range}_{y_range}.npy"))

    if not precomputed or force_recompute:
        try:
            if ray_visible_devices:
                os.environ["CUDA_VISIBLE_DEVICES"]=",".join(map(str, ray_visible_devices))

            num_gpus = len(ray_visible_devices) \
                if ray_visible_devices != None \
                else torch.cuda.device_count()

            os.environ['PYTHONPATH'] = os.getcwd()  
            ray.init(num_gpus=num_gpus, include_dashboard=include_ray_dashboard)

            actor_critic, _ = exp.model.load_from_config(run, "cpu")
            coordinates = Coordinates(actor_critic[0], v0, v1) #v0, v1

            x = np.linspace(x_range[0], x_range[1], num_steps)
            y = np.linspace(y_range[0], y_range[1], num_steps)
            XX, YY = np.meshgrid(x, y)

            print("Generating loss landscape ...")
            aggr = ray.get([evaluate_loss_for_parameters.remote(exp, coordinates, x, y, use_safety_layer) \
                            for x, y in zip(XX.flatten(), YY.flatten())])
            
            losses, purities, efficiencies = map(list, zip(*aggr))
            

            losses = np.stack(losses).reshape(num_steps, num_steps)
            purities = np.stack(purities).reshape(num_steps, num_steps)
            efficiencies = np.stack(efficiencies).reshape(num_steps, num_steps)

            np.save(os.path.join(save_dir, f"loss_landscape_{x_range}_{y_range}.npy"), losses)
            np.save(os.path.join(save_dir, f"eff_landscape_{x_range}_{y_range}.npy"), efficiencies)
            np.save(os.path.join(save_dir, f"pur_landscape_{x_range}_{y_range}.npy"), purities)
            np.save(os.path.join(save_dir, "xx.npy"), XX)
            np.save(os.path.join(save_dir, "yy.npy"), YY)
            
            if ray_visible_devices:
                del os.environ["CUDA_VISIBLE_DEVICES"]
                del os.environ['PYTHONPATH']
        except Exception:
            raise
        finally:
            try:
                del os.environ["CUDA_VISIBLE_DEVICES"]
                del os.environ['PYTHONPATH']
            except:
                pass
            ray.shutdown()
            
    else: 
        losses = np.load(os.path.join(save_dir, f"loss_landscape_{x_range}_{y_range}.npy"))
        purities = np.load(os.path.join(save_dir, f"pur_landscape_{x_range}_{y_range}.npy"))
        efficiencies = np.load(os.path.join(save_dir, f"eff_landscape_{x_range}_{y_range}.npy"))
        XX = np.load(os.path.join(save_dir, "xx.npy"))
        YY = np.load(os.path.join(save_dir, "yy.npy"))

    return XX, YY, losses, purities, efficiencies, expl_var