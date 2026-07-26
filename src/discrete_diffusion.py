

from abc import abstractmethod

from diffusiongym.base_models.base import BaseModel
from diffusiongym.schedulers.base import Scheduler, NoiseSchedule
from diffusiongym.types import DDTensor
import torch
from diffusion import Diffusion, sample_categorical
from typing import Any

class DiscreteModel(BaseModel[DDTensor]):
    """Base class for discrete diffusion models."""

    output_type = "discrete"

    def __init__(self, device: torch.device):
        super().__init__(device)
        self.mask_index = 0  
        
    @abstractmethod
    def reverse(self, x: DDTensor, t: torch.Tensor, dt: torch.Tensor, **kwargs: Any) -> tuple[DDTensor, DDTensor]:
        """Reverse step of the diffusion process.

        Parameters
        ----------
        x : DDTensor
            Current state of the system.
        t : torch.Tensor
            Current time step.
        dt : torch.Tensor
            Time step size.
        **kwargs : Any
            Additional keyword arguments.

        Returns
        -------
        tuple[DDTensor, DDTensor]
            A tuple containing the next state and the log probability of the transition, in that order.
        """
        pass
    
class PeptuneModel(DiscreteModel[DDTensor]):
    """Pre-trained FlowMol on GEOM-Drugs and QM9."""

    output_type = "discrete"

    def __init__(self, config, tokenizer, scheduler_params: tuple[float, float, float, float], device: torch.device):
        super().__init__(device)
        self.peptune_model = Diffusion(config=config, tokenizer=tokenizer).double()
        checkpoint = torch.load(config.checkpoint, map_location="cpu", weights_only=False, mmap=True)
        self.peptune_model.load_state_dict(checkpoint["state_dict"], strict=True)
        
        self.seq_length = config.sampling.seq_length
        self.mask_index = tokenizer.mask_token_id

        self._scheduler: Scheduler[DDTensor] =  Scheduler()# TODO: Placeholder for the actual scheduler, which should be defined with diffusiongym typings
        self._scheduler.noise_schedule =  self.peptune_model.noise # TODO: Placeholder for the actual noise schedule, which should be defined with diffusiongym typings NoiseSchedule

    @property
    def scheduler(self) -> Any:
        """Scheduler used for sampling."""
        return self._scheduler

    def sample_p0(self, n: int, **kwargs: Any) -> tuple[DDTensor, dict[str, Any]]:
        data = self.peptune_model.sample_prior(n, self.seq_length).to(self.device)
        return DDTensor(data), kwargs

    def postprocess(self, x: DDTensor, t: torch.Tensor, dt: torch.Tensor) -> DDTensor:
        x, t, dt = x.data, t.data, dt.data
        mask_positions = (x == self.mask_index)        # (B, L) bool # different name at innit but not more than that

        any_mask_global = mask_positions.any().item()  # true if mask remains
        if any_mask_global:
            _, x = self.single_noise_removal(x, t=t, dt=dt)
            
        x = self.peptune_model.tokenizer.batch_decode(x)
        return DDTensor(x)
    
    def forward(self, x: DDTensor, t: torch.Tensor, **kwargs: Any) -> DDTensor:
        sigma_t, _ = self._scheduler.noise_schedule(t) # TODO: For you or the AI seeing this: most likely we want this in the noise scheduler
        attn_mask = kwargs.get("attn_mask", None) # TODO: Figure the attn mask
        log_prob = self.peptune_model.forward(x.data, sigma=sigma_t, attn_mask=attn_mask)
        return DDTensor(log_prob)

    
    def reverse(self, x: DDTensor, t: torch.Tensor, dt: torch.Tensor, **kwargs) -> tuple[DDTensor, DDTensor]:
        assert self.config.noise.type == 'loglinear' # TODO: there's 2 noising schedules at forard but only one at backward?
        p_x0 = kwargs.get("p_x0", None)
        
        if t.ndim > 1:
            t = t.squeeze(-1)
        assert t.ndim == 1
        
        change_prob_t = t[:, None, None]
        change_prob_s = (t - dt)[:, None, None]
        
        assert change_prob_t.ndim == 3, change_prob_t.shape
        
        #if p_x0 is None:
        log_prob = self.forward(x, t, **kwargs)
        p_x0 = log_prob.exp()
        
        assert change_prob_t.ndim == p_x0.ndim
        
        q_xs = p_x0 * (change_prob_t - change_prob_s)
        
        q_xs[:, :, self.mask_index] = change_prob_s[:, :, 0]
        
        x_changed = sample_categorical(q_xs)
        
        copy_flag = (x != self.mask_index).to(x.dtype)
        
        x_next = copy_flag * x + (1 - copy_flag) * x_changed
        
        return DDTensor(x_next), DDTensor(log_prob)
