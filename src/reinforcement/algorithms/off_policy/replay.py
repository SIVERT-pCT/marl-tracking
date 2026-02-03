from typing import Tuple
import torch

class TensorRingBuffer:
    def __init__(self, capacity: int, shape: Tuple[int], dtype: torch.dtype, fill_value: any, device: str = "cpu") -> None:
        self._ptr = 0
        self._shape = shape
        self._device = device
        self._capacity = capacity
        self._curr_len = 0
        self._fill_value = fill_value
        self._buffer = torch.empty([capacity, *shape], dtype=dtype).fill_(fill_value)
        
    def append(self, x: torch.Tensor):
        if len(self._shape) != 0:
            assert len(x.shape) == len(self._shape)
            assert x.shape[0] <= self._shape[0]
            assert all([x.shape[i] == self._shape[i] for i in range(1, len(x.shape))])
        
            self._buffer[self._ptr,:x.shape[0]] = x.to(self._device)
            self._buffer[self._ptr,x.shape[0]:] = self._fill_value
            
        else:
            self._buffer[self._ptr] = x.to(self._device)
            
        self._ptr = (self._ptr + 1) % self._capacity
        self._curr_len = min(self._curr_len + 1, self._capacity)
        
    def __len__(self):
        return self._curr_len
    
    def __getitem__(self, key):
        return self._buffer[key]


class ExperienceReplayBuffer:
    def __init__(self, capacity: int, max_actions: int, max_agents: int, 
                 terminal_actions: bool, device: str = "cpu") -> None:
        self.device = device
        self.data_dict = {
            "obs_feat": TensorRingBuffer(capacity, (max_agents, 56), dtype=torch.float, fill_value=0.0),
            "act_feat": TensorRingBuffer(capacity, (max_agents, max_actions, 56), dtype=torch.float, fill_value=0.0),
            "act_mask": TensorRingBuffer(capacity, (max_agents, max_actions), dtype=torch.bool, fill_value=True),
            "agent_mask": TensorRingBuffer(capacity, (max_agents, ), dtype=torch.bool, fill_value=True),
            "act_seed_mask": TensorRingBuffer(capacity, (max_agents, ), dtype=torch.bool, fill_value=True),
            "sim": TensorRingBuffer(capacity, (max_agents, max_actions), dtype=torch.float, fill_value=0.0),
            "act": TensorRingBuffer(capacity, (max_agents, ), dtype=torch.long, fill_value=-1),
            "act_probs": TensorRingBuffer(capacity, (max_agents, max_actions + int(terminal_actions)), dtype=torch.float32, fill_value=0.0),
            "o_pos": TensorRingBuffer(capacity, (max_agents, 3), torch.float32, fill_value=-500),
            "c_pos": TensorRingBuffer(capacity, (max_agents, 3), torch.float32, fill_value=-500),
            "a_pos": TensorRingBuffer(capacity, (max_agents, 3), torch.float32, fill_value=-500),
            "reward": TensorRingBuffer(capacity, (), torch.float32, fill_value=0.0),
            "done": TensorRingBuffer(capacity, (), torch.bool, fill_value=True),
            "nit": TensorRingBuffer(capacity, (), torch.bool, fill_value=False)
        }

    def __len__(self):
        return len(self.data_dict["done"])
    
    def update(self, obs_feat, act_feat, sim, act_mask, act_seed_mask, act, 
               act_probs, o_pos, c_pos, a_pos, reward, done, nit, **kwargs):
        
        arg_dict = locals()    # Fetch the method locals (arguments) and remove self
        del arg_dict["self"]   # since it doesn't contain any information about the episode
        del arg_dict["kwargs"] # kwargs argument was added to ignore additional items in step dict

        for key, value in arg_dict.items():             
            if not done.all() or key == "done":
                self.data_dict[key].append(value.cpu())
            else:
                self.data_dict[key].append(self.data_dict[key][-1])
        
        if not done.all():
            self.data_dict["agent_mask"].append(torch.zeros_like(sim[:,0]).bool())
        else:
            self.data_dict["agent_mask"].append(self.data_dict["agent_mask"][1]) #[-1:][0]
            
    def can_sample_n(self, n: int): 
        return len(self) == self.data_dict["done"]._capacity
    
    def get_sampling_weights(self, nit: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
            p = nit[~done].sum()/nit[~done].numel()
            return torch.where(nit, 1 - p, p)
    
    def sample(self, batch_size: int = 128):       
        #Do not sample experience where all done
        p = (~torch.tensor(list(self.data_dict["done"][:-1]))).float()
        
        #do not use experience from last write (t+1 is not existent)
        if self.data_dict["nit"]._ptr != len(p):
            p[self.data_dict["nit"]._ptr] = 0.0
        
        src_indices = torch.multinomial(p, batch_size, replacement=True)
        return self._sample_from_indices(src_indices)
        
    
    def _sample_from_indices(self, src_indices: torch.Tensor) -> dict:
        trg_indices = src_indices + 1

        indices = torch.cat((src_indices, trg_indices))
        transition_data = {"current": dict(),"next": dict()}
        
        for key in self.data_dict.keys():            
            d = self.data_dict[key][indices]
            d = d.to(self.device)
            
            transition_data["current"][key] = d[:len(src_indices)]
            transition_data["next"][key] = d[len(src_indices):]
            
        return transition_data
    
    
def get_network_features(batch: dict, state: str = "current"):
    return {"act_feat": batch[state]["act_feat"],
            "obs_feat": batch[state]["obs_feat"],
            "act_mask": batch[state]["act_mask"],
            "agent_mask": batch[state]["agent_mask"],
            "sim": batch[state]["sim"],
            "hidden": None}

def get_agent_masks(batch: dict):
    return (batch["current"]["agent_mask"], batch["next"]["agent_mask"])
