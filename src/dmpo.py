import numpy as np
from contextlib import contextmanager
from dataclasses import dataclass
from omegaconf import DictConfig
from typing import Callable, Optional

import torch
from torch.utils.data import Dataset, ConcatDataset

from diffusiongym.base_models import BaseModel
from diffusiongym.environments import Environment, Sample
from diffusiongym.schedulers import MemorylessNoiseSchedule
from diffusiongym.types import D

from discrete_env import DiscreteEnvironment
from discrete_diffusion import DiscreteModel


@dataclass
class DMPOSample:
    ts: torch.Tensor
    log_rnd: torch.Tensor
    x_final: torch.Tensor
    full_env_sample: Optional[Sample] = None
    


class DMPODataset(Dataset):
    def __init__(self, dmpo_sample: DMPOSample):
        self.sample = dmpo_sample
        self.T = self.sample.ts.size(0)
        self.bs = 1

    def __len__(self):
        return self.bs

    def __getitem__(self, index) -> DMPOSample:
        return self.sample





def loss_wdce(policy_model, log_rnd, x, num_replicates=16, weight_func=lambda l: 1/l, eps=1e-3, centering=False, uniform_weights=False):
    r"""
    Weighted denoising cross entropy loss
    X_T ~ P^u_T and weights \log\frac{dP^*}{dP^u}(X)
    
    log_rnd: [B]; x: [B, L] (no mask)
    num_replicates: R, number of replicates of each row in x
    weight_func: w(lambda) for each sample, 1/lambda by default
    uniform_weights: if True, use constant 1/B weights instead of softmax(log_rnd)
    """
    mask_index = policy_model.mask_index
    if hasattr(policy_model, 'module'):
        policy_model = policy_model.module
    
    batch = x.repeat_interleave(num_replicates, dim=0) # [B*R, L]
    
    if uniform_weights:
        batch_weights = torch.ones(x.shape[0], device=x.device, dtype=torch.float32) / x.shape[0]
    else:
        batch_weights = log_rnd.detach().softmax(dim=-1) # [B]
        if centering:
            batch_weights = batch_weights - batch_weights.mean(dim=-1, keepdim=True)
    
    batch_weights = batch_weights.repeat_interleave(num_replicates, dim=0)
    
    lamda = torch.rand(batch.shape[0], device=batch.device) # [B*R]
    lamda_weights = weight_func(lamda).clamp(max=1e5) # [B*R]
    
    masked_index = torch.rand(*batch.shape, device=batch.device) < lamda[..., None] # [B*R, D]
    perturbed_batch = torch.where(masked_index, mask_index, batch)
    
    # add time conditioning
    t = lamda 
    sigma_t = -torch.log1p(-(1 - eps) * t)
    attn_mask = torch.ones_like(perturbed_batch).to(policy_model.device)
    
    # compute logits
    logits = policy_model(perturbed_batch, attn_mask=attn_mask, sigma=sigma_t)
    losses = torch.zeros(*batch.shape, device=batch.device, dtype=logits.dtype) # [B*R, D]
    losses[masked_index] = torch.gather(input=logits[masked_index], dim=-1,
                                        index=batch[masked_index][..., None]).squeeze(-1)
    return - (losses.sum(dim=-1) * lamda_weights * batch_weights).mean()


class DMPOTrainer:
    def __init__(
        self,
        config: DictConfig,
        env: DiscreteEnvironment,
        fine_model: DiscreteModel,
        base_model: DiscreteModel,
        reward_fn: Callable,
        device: Optional[torch.device] = None,
        verbose: bool = False,
    ):
        self.config = config
        self.sampling_config = config.sampling
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.verbose = verbose

        self.clip_grad_norm = config.get("clip_grad_norm", 1e5)
        self.clip_loss = config.get("clip_loss", 0.5)

        self.env = env
        self.fine_model = fine_model
        self.base_model = base_model
        self.fine_model.to(self.device)
        self.base_model.to(self.device)

        self.reward_fn = reward_fn

        self.configure_optimizers()

    def configure_optimizers(self):
        if hasattr(self, "optimizer"):
            del self.optimizer
        self.optimizer = torch.optim.Adam(self.fine_model.parameters(), lr=self.config.lr)

    def get_model(self):
        return self.fine_model

    # GENERATE DATASET

    def generate_dataset(self):
        """Build training dataset by running the adjoint ODE over sampled trajectories."""
        datasets = []
        self.fine_model.eval()
        self.base_model.eval()


        iterations = max(1, self.sampling_config.num_samples // self.config.batch_size)
        for _ in range(iterations):
            with torch.no_grad():
                env_sample = self.env.sample(self.config.batch_size, pbar=False)

            dmpo_sample = self.solve(samples=env_sample.sample, trajectory=env_sample.trajectory, log_ps=env_sample.log_p, timestep=env_sample.timesteps)
            dmpo_sample.full_env_sample = env_sample
            datasets.append(DMPODataset(dmpo_sample))

        if not datasets:
            return None
        return ConcatDataset(datasets)

    def solve(self, samples: D, trajectory: list[D], log_ps: list[D], timestep: torch.Tensor) -> DMPOSample:
        """Solve the adjoint ODE for a batch of trajectories."""
        # TODO: check timestep order, code roughly says we need to go same direction from the generative process
        batch_size = trajectory[0].shape[0]
        log_rnd = torch.zeros(batch_size, device=self.device)

        for i, t in enumerate(timestep):
            x, x_next, log_p = trajectory[i], trajectory[i + 1], log_ps[i] #TODO: DOUBLE CHECK IF X AND XNEXT IS REALLY THE CORRECT THING TO DO HERE
            copy_flag = (x == self.base_model.mask_index)
            log_pre = self.base_model.forward(x, t, {'attention_mask': None})
            log_pre_token = log_pre.gather(-1, x_next.unsqueeze(-1)).squeeze(-1)  # [B*batch,L]

            # sum only over the sites actually sampled this step (i.e., where parent was mask)
            assert copy_flag.dtype == torch.bool, "copy_flag must be bool"
            changed_mask = (not copy_flag)
            # mask of tokens that were unmasked in this step
            unmasked_this_step = (changed_mask & (x_next != self.mask_index)).to(log_pre_token.dtype)
            
            log_pretrained_step = (log_pre_token * unmasked_this_step).sum(dim=-1)
            log_policy_step = (log_p * unmasked_this_step).sum(dim=-1)
            log_rnd += log_policy_step - log_pretrained_step
        rewards = self.reward_fn(samples)
        log_rnd = log_rnd + rewards #TODO: this looks mad stupid, is this what we want?
        return DMPOSample(
            ts=timestep,
            log_rnd=log_rnd,
            x_final=samples
        )


    # FINETUNE
    def train_step(self, sample: DMPOSample) -> torch.Tensor:
        loss = loss_wdce(self.fine_model, sample.log_rnd, sample.x_final, self.config.num_replicates, weight_func=lambda l: 1/l, centering=self.config.centering)

        self.optimizer.zero_grad()

        if self.clip_loss > 0.0:
            loss = torch.clamp(loss, min=0.0, max=self.clip_loss)
            
        loss.backward(retain_graph=False)
        
        if self.clip_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.fine_model.parameters(), self.clip_grad_norm)

        self.optimizer.step()
        return loss.item()

    def finetune(self, dataset, steps=None, debug=False):
        c = 0
        losses = []
        self.fine_model.to(self.device)
        self.fine_model.train()
        self.optimizer.zero_grad()

        idxs = np.random.permutation(len(dataset))
        if steps is not None:
            idxs = idxs[:steps]

        for idx in idxs:
            sample = dataset[int(idx)]
            loss_i = self.train_step(sample)
            losses.extend(loss_i)
            c += 1

        del dataset
        return losses if debug else sum(losses) / c
