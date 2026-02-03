
import os

from src.utils.graph import TGraph
from src.utils.seeding import CorruptedGroundTruthSeeding, GroundTruthSeeding
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

import fcntl
import random
from copy import deepcopy
from itertools import chain
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import jsons
import torch
import numpy as np
import pandas as pd
from torch import nn
from tqdm import tqdm
from typing import Union
from torch.optim import Adam
from functools import partial
from deepdiff import DeepDiff

from src.embedding.gnn import GatConvEmbedding
from src.utils.logging import CheckpointWriter
from src.supervised.datasets import TrackDataset
from src.utils.eval import get_metrics_for_dataset
from src.reinforcement.algorithms.on_policy.ppo import PPOAgent
from src.reinforcement.sampling import evaluate_actions
from src.reinforcement.models.safety import SafetyPolicyLayer 
from src.reinforcement.algorithms.on_policy.mappo import MAPPOAgent
from src.reinforcement.algorithms.off_policy.matd3 import MATD3GAgent
from src.reinforcement.environment import ParallelEnvironmentDataset
from src.reinforcement.models.actor_critic import (PointerActorCritic, PointerActorCriticMARL, QValueDecompositionNetwork, 
                                                 TwinValueDecompositionNetwork, ValueDecompositionNetwork)


def set_random_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False  
    torch.use_deterministic_algorithms(True, warn_only=True)


def delete_test_info(json: dict):
    json = jsons.dumps(json, strip_privates=True) #FIXME:
    json = jsons.loads(json)
    
    keys = ["directory", "test_events", "test_files"]
    for key in keys:
        del json["dataset"][key]

    return json


class LockDirectory():
    def __init__(self, directory):
        if not os.path.exists(directory):
            os.makedirs(directory)

        self.directory = directory

    def __enter__(self):
        self.dir_fd = os.open(self.directory, os.O_RDONLY)
        try:
            fcntl.flock(self.dir_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except IOError as ex:             
            raise Exception(f"Another training instance is already running in dir {self.directory} - quitting.")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # fcntl.flock(self.dir_fd,fcntl.LOCK_UN)
        os.close(self.dir_fd)


class ConfigBase(ABC):
    def __init__(self) -> None:
        pass
    
    def to_json(self, del_test_info: bool = False, no_jdkwargs: bool = False):
        d = self.__dict__
        if del_test_info: d = delete_test_info(d)
        jdkwargs =  None if no_jdkwargs else {"indent": 4}
        return jsons.dumps(d, jdkwargs=jdkwargs, strip_privates=True)
    
    def to_file(self, path: str):
        with open(path, "w") as f:
            f.write(self.to_json())
    
    @classmethod
    def from_json(cls, data: str, to_object: bool = True):
        if to_object:
            return jsons.loads(data, cls)
        else:
            return jsons.loads(data)
    
    @classmethod
    def from_file(cls, path: str, to_object: bool = True):
        with open(path, "r") as f:
            return cls.from_json(f.read(), to_object)

    
class DatasetConfig(ConfigBase):
    def __init__(self, directory: str, train_file: str, test_files: Union[Dict[str, str], None],
                 train_events: int, test_events: Union[List[int], None], filter_secondaries: bool = False,
                 skip_tracker: bool = False, cluster_threshold: int = 2) -> None:
        
        super().__init__()
        self.directory = directory
        self.train_file = train_file
        self.test_files = test_files
        self.train_events = train_events
        self.test_events = test_events
        self.filter_secondaries = filter_secondaries
        self.skip_tracker = skip_tracker
        self.cluster_threshold = cluster_threshold
        
        
    def _get_config_dir(self):
        return os.path.join(self.directory, "dataset.json")

    def exists(self):
        f = self._get_config_dir()
        
        if not os.path.exists(self.directory) or \
           not os.path.exists(f) :
            return False, False
    
        try: comp = DatasetConfig.from_file(f)
        except: return False, False
        
        return True, comp.__dict__ == self.__dict__
    
         
    def generate_from_config(self, device: str = "cpu"):
        exists, matches = self.exists()
        
        if exists and matches:
            print("Skipping dataset creation..."); return
        elif exists and not matches:
            raise ValueError("Existing dataset does not match the dataset specified in config.")
        
        print("Generating datasets from config...")
        train_dir_join = f"{self.directory}/train_{self.train_events}"
        ParallelEnvironmentDataset.from_file(self.train_file, train_dir_join, self.train_events, skip_tracker=self.skip_tracker, 
                                             filter_secondaries=self.filter_secondaries, cluster_threshold=self.cluster_threshold, 
                                             device=device)
        
        if self.test_files != None:
            for events in tqdm(self.test_events):
                ParallelEnvironmentDataset.from_files(self.test_files.values(), self.test_files.keys(), "test", self.directory, 
                                                    events, skip_tracker=self.skip_tracker, filter_secondaries=self.filter_secondaries, 
                                                    cluster_threshold=self.cluster_threshold, device=device)
            
        with open(self._get_config_dir(), "w") as f:
            f.write(self.to_json())
            
    
    def load_train_from_config(self, device: str = "cpu"):
        train_dir_join = f"{self.directory}/train_{self.train_events}"
        return ParallelEnvironmentDataset(train_dir_join, device=device)
    
    def iterate_events(self):
        for events in self.test_events:
            yield events
            
    def iterate_phantoms(self):
        for phantom in self.test_files.keys():
            yield phantom
    
    def load_test_from_config(self, phantom, events, device: str = "cpu"):
        dir_join = f"{self.directory}/test_{phantom}/{events}"
        dataset = ParallelEnvironmentDataset(dir_join, device=device)
        return dataset
        
    
class NetworkConfig(ConfigBase):
    def __init__(self) -> None:
        super().__init__()
        self._network_name = None
        
    @abstractmethod
    def generate_from_config(self, device: str):
        pass
    
    def load_from_config(self, model_dir: str, run: int, device: str):
        model = self.generate_from_config(device)
        file_path = os.path.join(model_dir, f"{self._network_name}_{run}.pt")
        model.load_state_dict(torch.load(file_path, map_location=device))
        return model
    
    def save_model(self, model: nn.Module, model_dir: str, run: int):
        save_dir = os.path.join(model_dir, f"{self._network_name}_{run}.pt")
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        torch.save(model.state_dict(), save_dir)
        
    @classmethod
    def from_json(cls, data: str, to_object: bool = True):
        types = None
        return super().from_json(data, to_object, types)            
                

class EmbeddingNetConfig(NetworkConfig):
    def __init__(self, node_features: int, embedding_dim: int) -> None:
        super().__init__()
        self.node_features = node_features
        self.embedding_dim = embedding_dim
        self._network_name = "embedding_net"
        
    def generate_from_config(self, device: str) -> GatConvEmbedding:
        args = deepcopy(self.__dict__)
        del args["_network_name"]
        
        return GatConvEmbedding(**args).to(device)
    
    def load_from_config(self, model_dir: str, run: int, device: str):
        return super().load_from_config(model_dir, run, device)
    
    def save_model(self, model: nn.Module, model_dir: str, run: int):
        return super().save_model(model, model_dir, run)
     
        
class PointerActorCriticConfig(NetworkConfig):
    def __init__(self, act_size: int, obs_size: int, emb_size: int, sim_scaling: int = 100,
                 use_act_enc: bool = True, enc_type: str = "PE-ARF", pomdp: bool = False) -> None:
        super().__init__()
        self.act_size = act_size
        self.obs_size = obs_size
        self.emb_size = emb_size
        self.sim_scaling = sim_scaling
        self.use_act_enc = use_act_enc
        self.enc_type = enc_type
        self.pomdp = pomdp
        self._network_name = "actor_critic"
        self.has_stochastic_policy = True
        
    def generate_from_config(self, device: str) -> PointerActorCritic:
        args = deepcopy(self.__dict__)
        del args["_network_name"]

        return PointerActorCritic(**args).to(device)
    
    def load_from_config(self, model_dir: str, run: int, device: str):
        return super().load_from_config(model_dir, run, device)
    
    def save_model(self, model: nn.Module, model_dir: str, run: int):
        return super().save_model(model, model_dir, run)
    
    
class PointerActorCriticConfigMARL(NetworkConfig):
    def __init__(self, obs_size: int, act_size: int, emb_size: int, use_hard_softmax: bool, 
                 has_stochastic_policy: bool, share_critic_parameters: bool) -> None:
        super().__init__()
        self.obs_size = obs_size
        self.act_size = act_size
        self.emb_size = emb_size
        self.use_hard_softmax = use_hard_softmax
        self.share_critic_parameters = share_critic_parameters
        self.has_stochastic_policy = has_stochastic_policy
        self._network_name = "pointer_network"
        
    def generate_from_config(self, device: str):
        args = deepcopy(self.__dict__)
        del args["_network_name"]
        return PointerActorCriticMARL(**args).to(device)
    
    def load_from_config(self, model_dir: str, run: int, device: str):
        return super().load_from_config(model_dir, run, device)
    
    def save_model(self, model: nn.Module, model_dir: str, run: int):
        return super().save_model(model, model_dir, run)

    
class ValueDecompositionNetworkConfig(NetworkConfig):
    def __init__(self, dim: int, aggr: str,
                 is_state_action_value_function: bool, 
                 is_twin_value_network: bool,
                 gamma: Optional[float]) -> None:
        
        super().__init__()
        self.dim = dim
        self.aggr = aggr
        self.gamma = gamma
        self.is_state_action_value_function = is_state_action_value_function
        self.is_twin_value_network = is_twin_value_network
        self._network_name = "vaue_decomposition_network"
    
    def generate_from_config(self, device: str):
        args = deepcopy(self.__dict__)
        del args["is_twin_value_network"]
        del args["is_state_action_value_function"]
        del args["_network_name"]

        if self.is_twin_value_network:
            vdn_base = QValueDecompositionNetwork if self.is_state_action_value_function else ValueDecompositionNetwork 
            if isinstance(vdn_base, ValueDecompositionNetwork):
                del args["gamma"]
            else:
                assert args["gamma"] is not None

            return TwinValueDecompositionNetwork(vdn_base, **args).to(device)
        else:
            del args["gamma"]
            return ValueDecompositionNetwork(**args).to(device)
    
    def load_from_config(self, model_dir: str, run: int, device: str):
        return super().load_from_config(model_dir, run, device)
    
    def save_model(self, model: nn.Module, model_dir: str, run: int):
        return super().save_model(model, model_dir, run)
    
    
class FactoredActorCriticConfigMARL(NetworkConfig):
    def __init__(self, actor_critic: PointerActorCriticConfigMARL, 
                 value_network: ValueDecompositionNetworkConfig) -> None:
        
        self.actor_critic = actor_critic
        self.value_network = value_network
        
    def generate_from_config(self, device: str):
        return [self.actor_critic.generate_from_config(device),
                self.value_network.generate_from_config(device)]
        
    def load_from_config(self, model_dir: str, run: int, device: str):
        return [self.actor_critic.load_from_config(model_dir, run, device),
                self.value_network.load_from_config(model_dir, run, device)]
        
    def save_model(self, actor_critic: Tuple[nn.Module, nn.Module], model_dir: str, run: int):
        self.actor_critic.save_model(actor_critic[0], model_dir, run)   
        self.value_network.save_model(actor_critic[1], model_dir, run)
    
    
class OptimizerConfig(ConfigBase):
    def __init__(self, lr: float, batch_size: int) -> Any:
        self.lr = lr
        self.batch_size = batch_size
    
    def generate_from_config(self, params):
        return Adam(lr=self.lr, params=params, amsgrad=True)
    
                
class ModelConfig(ConfigBase):
    def __init__(self, model_dir: str, 
                 actor_critic: Union[FactoredActorCriticConfigMARL, PointerActorCriticConfig], 
                 embedding_net: Optional[EmbeddingNetConfig]) -> None:
        
        super().__init__()
        self.model_dir = model_dir
        self.actor_critic = actor_critic
        self.embedding_net = embedding_net 
        
    def generate_from_config(self, device: str) -> Tuple[Union[PointerActorCritic, 
                                                               Tuple[PointerActorCriticConfigMARL, 
                                                                     FactoredActorCriticConfigMARL]], 
                                                         GatConvEmbedding]:
        return self.actor_critic.generate_from_config(device), \
               self.embedding_net.generate_from_config(device) if self.embedding_net else None
               
    def load_from_config(self, run: int, device: str) -> Tuple[Union[PointerActorCritic, 
                                                               Tuple[PointerActorCriticConfigMARL, 
                                                                     FactoredActorCriticConfigMARL]], 
                                                         GatConvEmbedding]:
        return self.actor_critic.load_from_config(self.model_dir, run, device), \
               self.embedding_net.load_from_config(self.model_dir, run, device) if self.embedding_net else None
               
    def save_models(self, actor_critic, embedding_net, run: int):
        self.actor_critic.save_model(actor_critic, self.model_dir, run)
        if self.embedding_net:
            self.embedding_net.save_model(embedding_net, self.model_dir, run)   
    

class CorruptedSeedingConfig(ConfigBase):
    def __init__(self, eps_s: float) -> None:
        self.eps_s = eps_s

    def generate_from_config(self) -> Callable[[TGraph], CorruptedGroundTruthSeeding]:
        return lambda graph: CorruptedGroundTruthSeeding(graph, self.eps_s)
    
class SafetyLayerConfig(ConfigBase):
    def __init__(self, lam: float, xi: float) -> None:
        super().__init__()
        self.lam = lam
        self.xi = xi
        
    def generate_from_config(self) -> SafetyPolicyLayer:
        return SafetyPolicyLayer(**self.__dict__)
    
class AgentConfig(ConfigBase):
    def __init__(self) -> None:
        super().__init__()
        
    @abstractmethod
    def generate_from_config() -> any:
        pass
    
class PPOAgentConfig(AgentConfig):
    def __init__(self, lr: float, gamma: float, step: int, gae_gamma: float, gae_lambda: float,
                 gae_alpha: float, embedding_type: str, clip_p: float, clip_v: float,
                 epochs: int, batch_size: int, e_loss_scale: float, v_loss_scale: float, 
                 tensorboard: bool, reward_norm: bool = True) -> None:
        super().__init__()
        self.lr = lr
        self.gamma = gamma 
        self.step =  step
        self.gae_gamma = gae_gamma
        self.gae_lambda = gae_lambda
        self.gae_alpha = gae_alpha
        self.embedding_type = embedding_type
        self.clip_p = clip_p 
        self.clip_v = clip_v
        self.epochs = epochs
        self.batch_size = batch_size
        self.e_loss_scale = e_loss_scale
        self.v_loss_scale = v_loss_scale
        self.tensorboard = tensorboard
        self.reward_norm = reward_norm
        
    def generate_from_config(self, actor_critic, embedding_net) -> PPOAgent:
        return PPOAgent(actor_critic=actor_critic, embedding_net=embedding_net, 
                        **self.__dict__)
        
        
class MAPPOAgentConfig(AgentConfig):
    def __init__(self, lr, gae_gamma, gae_lambda, gae_alpha, clip_p, clip_v, 
                 v_loss_scale: float, e_loss_scale: float, environments: int, 
                 epochs: int) -> None:
        super().__init__()
        self.lr = lr
        self.gae_gamma = gae_gamma
        self.gae_lambda = gae_lambda
        self.gae_alpha = gae_alpha
        self.clip_p = clip_p
        self.clip_v = clip_v 
        self.v_loss_scale = v_loss_scale
        self.e_loss_scale = e_loss_scale
        self.environments = environments
        self.epochs = epochs

    def generate_from_config(self, actor_critic, embedding_net) -> MAPPOAgent:
        return MAPPOAgent(actor_critic, embedding_net, **self.__dict__)

class MATD3AgentConfig(AgentConfig):
    def __init__(self, lr: float, gamma: float, tau_step: int, 
                 embedding_type: str, max_train_actions: int, 
                 replay_buffer_size: int, batch_size: int, update_freq: int,
                 actor_loss_scale: float, safety_layer: Optional[SafetyLayerConfig],
                 corrupted_seeding: Optional[CorruptedSeedingConfig]) -> None:
        super().__init__()
        self.lr = lr
        self.tau_step = tau_step
        self.gamma = gamma
        self.update_freq = update_freq
        self.actor_loss_scale = actor_loss_scale
        self.embedding_type = embedding_type
        self.max_train_actions = max_train_actions
        self.replay_buffer_size = replay_buffer_size
        self.batch_size = batch_size
        self.safety_layer = safety_layer
        self.corrupted_seeding = corrupted_seeding
        
    def generate_from_config(self, actor_critic, embedding_net) -> MATD3GAgent:
        args = deepcopy(self.__dict__)
        del args["safety_layer"]
        del args["corrupted_seeding"]

        seeding = (lambda graph: GroundTruthSeeding(graph)) if self.corrupted_seeding is None else \
                  self.corrupted_seeding.generate_from_config()
        
        safety_layer = None if self.safety_layer == None else self.safety_layer.generate_from_config()
        return MATD3GAgent(actor_critic, embedding_net, safety_layer=safety_layer, seeding=seeding, **args)
        
        
class RunConfig(ConfigBase):
    def __init__(self, num_runs: int, num_steps: int) -> None:
        super().__init__()
        self.num_runs = num_runs 
        self.num_steps = num_steps


class CheckpointWriterConfig(ConfigBase):
    def __init__(self, checkpoint_dir: str, checkpoint_freq: int, half_precision: float) -> None:
        super().__init__()
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_freq = checkpoint_freq
        self.half_precision = half_precision

    def generate_partial_from_config(self):
        return partial(CheckpointWriter, **self.__dict__)
    
    def load_checkpoint_file(self, run: int):
        dtype_str = "fp16" if self.half_precision else "fp32"
        file_path = os.path.join(self.checkpoint_dir, f"checkpoints_{dtype_str}_{run}.npy")
        return np.load(file_path)

              
class ExperimentBase(ConfigBase):
    def __init__(self, dataset: DatasetConfig, model: ModelConfig, run: RunConfig,
                 checkpoint_writer: Optional[CheckpointWriterConfig]) -> None:
        super().__init__()
        self.checkpoint_writer = checkpoint_writer
        self.dataset = dataset
        self.model = model
        self.run = run
        
    def _get_config_dir(self):
        return os.path.join(self.model.model_dir, "experiment.json")

    def exists(self):
        f = self._get_config_dir()
        exists, matches = False, False
        
        if os.path.exists(self.model.model_dir) and \
           os.path.exists(f) :
            try: 
                comp = type(self).from_file(f, to_object=False)
                src  = delete_test_info(self.__dict__) #Do not compare test info to allow a split evaluation
                                                       #using multiple json configs with a shared underlying model   
                diff = DeepDiff(src, comp, ignore_order=True)
                exists, matches = True, diff == {}
            except Exception as e: 
                print(e)
            
        if not exists:
            print("Starting model training")
        elif exists and matches:
            print("Skipping model training...")
        elif exists and not matches:
            print(diff)
            raise ValueError("Trained model does not match the config.") 
    
        return exists and matches
    
    def print_message(self, exists):
        if exists:
            print("Skipping model training...")
        else:
            print("Starting model training...")
        
    @abstractmethod
    def train_model(self, device: str):
        raise NotImplementedError()   
    
    def generate_datasets(self, device: str = "cpu"):
        self.dataset.generate_from_config(device)
    
    def evaluate_model(self, device: str, file_prefix: Optional[str] = None):
        print("Starting model evaluation...")
        for phantom in tqdm(self.dataset.iterate_phantoms()):
            results = dict()
            
            for events in tqdm(self.dataset.iterate_events()):
                pur_mus, pur_stds, eff_mus, eff_stds, rej_mus, rej_stds = [], [], [], [], [], []
                results[str(events)] = {"pur_mu": [], "pur_std": [], 
                                        "eff_mu": [], "eff_std": [],
                                        "rej_mu": [], "rej_std": []}
                for run in tqdm(range(self.run.num_runs)):
                    ac, en = self.model.load_from_config(run, device)
                    dataset = self.dataset.load_test_from_config(phantom, events, device)
                    safety_layer = self.agent.safety_layer.generate_from_config() \
                        if hasattr(self, "agent") \
                            and hasattr(self.agent, "safety_layer")\
                            and self.agent.safety_layer != None \
                        else None
                    
                    seeding = self.agent.corrupted_seeding.generate_from_config() \
                        if hasattr(self, "agent") \
                            and hasattr(self.agent, "corrupted_seeding")\
                            and self.agent.corrupted_seeding != None \
                        else lambda graph: GroundTruthSeeding(graph)

                    results_df = get_metrics_for_dataset(dataset, ac, en, safety_layer, seeding=seeding)
                    
                    pur_mus += [results_df["pur"].mean()]; pur_stds += [results_df["pur"].std()]
                    eff_mus += [results_df["eff"].mean()]; eff_stds += [results_df["eff"].std()]
                    rej_mus += [results_df["rej"].mean()]; rej_stds += [results_df["rej"].std()]

                    interm_file_name_txt = f"{file_prefix}_results_{phantom}_{events}_{run}.txt" \
                          if file_prefix != None \
                          else f"results_{phantom}_{events}_{run}.txt"
                    
                    results_df.to_csv(os.path.join(self.model.model_dir, interm_file_name_txt))
                    
                results[str(events)]["pur_mu"] = np.array(pur_mus)
                results[str(events)]["pur_std"] = np.array(pur_stds)
                results[str(events)]["eff_mu"] = np.array(eff_mus)
                results[str(events)]["eff_std"] = np.array(eff_stds)
                results[str(events)]["rej_mu"] = np.array(rej_mus)
                results[str(events)]["rej_std"] = np.array(rej_stds)
        
            df = pd.DataFrame(results)

            file_name_txt = f"{file_prefix}_results_{phantom}.txt" if file_prefix != None else f"results_{phantom}.txt"
            file_name_pkl = f"{file_prefix}_results_{phantom}.pkl" if file_prefix != None else f"results_{phantom}.pkl"

            df.to_csv(os.path.join(self.model.model_dir, file_name_txt))
            df.to_pickle(os.path.join(self.model.model_dir, file_name_pkl))


class SVExperiment(ExperimentBase):
    def __init__(self, dataset: DatasetConfig, model: ModelConfig, run: RunConfig, 
                 optimizer: OptimizerConfig, checkpoint_writer: Optional[CheckpointWriterConfig]) -> None:
        
        super().__init__(dataset, model, run, checkpoint_writer)
        self.optimizer = optimizer
        
    def train_model(self, device: str):
        exists = self.exists()
        self.print_message(exists)
        if exists: return
         
        # Lock directory to avoid starting multiple 
        # training runs for a shared model config.
        with LockDirectory(self.model.model_dir):        
            max_actions = self.dataset.train_events
            for run in tqdm(range(self.run.num_runs)):
                set_random_seeds(run)
                dataset = self.dataset.load_train_from_config(device)
                track_dataset = TrackDataset(dataset)
                ac, en = self.model.generate_from_config(device)
                params = chain(*[ac.parameters(), en.parameters()])
                optimizer = self.optimizer.generate_from_config(params)
                
                for i in range(self.run.num_steps):
                    optimizer.zero_grad()
                    env, minibatch = track_dataset.sample_batch(self.optimizer.batch_size)
                    _, log_prob, _ = evaluate_actions(env, minibatch, ac, en, embedding_type="act")

                    loss = -(log_prob).mean()
                    loss.backward()
                    nn.utils.clip_grad.clip_grad_norm_(chain(*params), 0.5)
                    optimizer.step()

                self.model.save_models(ac, en, run)
            
            #Remove test info to allow a split evaluation
            #using multiple json configs with a shared underlying model
            with open(os.path.join(self.model.model_dir, "experiment.json"), "w") as f:
                f.write(self.to_json(del_test_info=True))

             
class RLExperiment(ExperimentBase):
    def __init__(self, dataset: DatasetConfig, model: ModelConfig,
                 agent: Union[PPOAgentConfig, MATD3AgentConfig, MAPPOAgentConfig], 
                 run: RunConfig, checkpoint_writer: Optional[CheckpointWriterConfig]) -> None:
        super().__init__(dataset, model, run, checkpoint_writer)
        self.agent = agent
            
    def train_model(self, device: str):
        should_exit = self.exists()
        if should_exit: return
        
        # Lock directory to avoid starting multiple 
        # training runs for a shared model config.
        with LockDirectory(self.model.model_dir):
            
            run_logs = []
            max_actions = self.dataset.train_events
            for run in tqdm(range(self.run.num_runs)):
                set_random_seeds(run)
                dataset = self.dataset.load_train_from_config(device)
                ac, en = self.model.generate_from_config(device)
                agent = self.agent.generate_from_config(ac, en)

                if self.checkpoint_writer == None:
                    _, log_dir = agent.train(dataset, self.run.num_steps, None, None)
                else:
                    writer_partial = self.checkpoint_writer.generate_partial_from_config()
                    with writer_partial(run=run) as writer:
                        _, log_dir = agent.train(dataset, self.run.num_steps, None, writer)

                run_logs += [log_dir]
                self.model.save_models(ac, en, run)
                
            runs_df = pd.DataFrame(run_logs, columns=["runs"])
            runs_df.to_csv(os.path.join(self.model.model_dir, f"run_logs.csv"))
                    
            #Remove test info to allow a split evaluation
            #using multiple json configs with a shared underlying model
            with open(os.path.join(self.model.model_dir, "experiment.json"), "w") as f:
                f.write(self.to_json(del_test_info=True))
        

class DecentralizedExecutionExperimentWrapper:
    def __init__(self, base_experiment: RLExperiment) -> None:
        self.base_experiment = base_experiment
        self.base_experiment.agent.safety_layer = None

    def evaluate_model(self, device:str):
        self.base_experiment.evaluate_model(device, "decentralized")


class CentralizedExecutionExperimentWrapper:
    def __init__(self, base_experiment: RLExperiment) -> None:
        self.base_experiment = base_experiment
        self.base_experiment.agent.safety_layer = SafetyLayerConfig(1, 1)
        self.base_experiment.model.actor_critic.has_stochastic_policy = False

    def evaluate_model(self, device: str):
        self.base_experiment.evaluate_model(device, "centralized")

    @property
    def model(self):
        return self.base_experiment.model