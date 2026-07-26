"""Base environment classes and interfaces for diffusiongym."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Generic, Iterable, Optional, Protocol

from diffusiongym.environments.base import Environment
import torch
from torch.utils.data._utils.collate import default_collate
from tqdm.auto import tqdm, trange

from diffusiongym.base_models import BaseModel
from diffusiongym.rewards import Reward
from diffusiongym.schedulers import MemorylessNoiseSchedule, Scheduler
from diffusiongym.types import D
from diffusiongym.utils import dict_to_device, index_dict

from discrete_diffusion import PeptuneModel



@dataclass
class DiscreteSample(Generic[D]):
    """A convenience wrapper for a batch of samples.

    Parameters
    ----------
    sample : D
        The final sample.
    latent : D
        The final latent.
    trajectory : list[D]
        Trajectory that lead to the final sample.
    timesteps : torch.Tensor
        Timestep grid used to sample.
    log_p : list[D]
        Log probabilities computed at each step.
    diffusions : list[D]
        Diffusions computed at each step.
    noises : list[D]
        Noises sampeld at each step.
    running_costs : torch.Tensor
        The running cost at each step for each trajectory.
    rewards : torch.Tensor
        Observed reward at the end of the sampling processes.
    info : dict
        Additional information returned by the reward function.
    cost_functionals : torch.Tensor
        Cost functionals, i.e., integral of running costs starting from t + reward.
    kwargs : dict
        Keyword arguments passed to the base model at each step.
    """

    sample: D
    latent: D
    trajectory: list[D]
    timesteps: torch.Tensor
    log_p: list[D]
    rewards: torch.Tensor
    info: dict[str, Any]
    kwargs: dict[str, Any]

    @property
    def num_steps(self):
        return self.timesteps.shape[0] - 1

    def __post_init__(self):
        n = len(self.sample)
        assert len(self.latent) == n, f"latent batch size != sample batch size, got {len(self.latent)} != {n}"
        assert len(self.trajectory[0]) == n, f"trajectory batch size != sample batch size, got {len(self.trajectory[0])} != {n}"
        assert len(self.log_p[0]) == n, f"log_p batch size != sample batch size, got {len(self.log_p[0])} != {n}"
        assert self.rewards.shape[0] == n, f"rewards batch size != sample batch size, got {self.rewards.shape[0]} != {n}"

        m = self.num_steps
        assert len(self.trajectory) == m + 1, f"trajectory length != number of steps + 1, got {len(self.trajectory)} != {m + 1}"
        assert len(self.log_p) == m, f"log_p length != number of steps, got {len(self.log_p)} != {m}"


    def __len__(self):
        return len(self.sample)

    def __getitem__(self, idx: int) -> "DiscreteSample[D]":
        return DiscreteSample(
            sample=self.sample[idx],
            latent=self.latent[idx],
            trajectory=[state[idx] for state in self.trajectory],
            timesteps=self.timesteps,
            log_p=[log_p[idx] for log_p in self.log_p],
            rewards=self.rewards[idx : idx + 1],
            info=index_dict(self.info, idx, idx + 1),
            kwargs=index_dict(self.kwargs, idx, idx + 1),
        )

    @staticmethod
    def concat(samples: list["DiscreteSample[D]"]) -> "DiscreteSample[D]":
        data_type = type(samples[0].sample)
        num_steps = samples[0].timesteps.shape[0] - 1

        all_kwargs = []
        all_info = []
        for sample in samples:
            for i in range(len(sample)):
                all_kwargs.append(index_dict(sample.kwargs, i))
                all_info.append(index_dict(sample.info, i))

        return DiscreteSample(
            sample=data_type.collate([x.sample for x in samples]),
            latent=data_type.collate([x.latent for x in samples]),
            trajectory=[data_type.collate([x.trajectory[t] for x in samples]) for t in range(num_steps + 1)],
            timesteps=samples[0].timesteps,
            log_p=[data_type.collate([x.log_p[t] for x in samples]) for t in range(num_steps)],
            rewards=torch.cat([x.rewards for x in samples], dim=0),
            info=default_collate(all_info),  # type: ignore
            kwargs=default_collate(all_kwargs),  # type: ignore
        )


class DiscreteEnvironment(ABC, Generic[D]):
    """Abstract base class for all environments.

    Parameters
    ----------
    base_model : BaseModel[D]
        The base generative model used in the environment.
    reward : Reward[D]
        The reward function used to compute the final reward.
    discretization_steps : int
        The number of discretization steps to use when sampling trajectories.
    """

    def __init__(
        self,
        base_model: PeptuneModel,
        reward: Reward[D],
        discretization_steps: int,
    ):
        self.base_model = base_model
        self.reward = reward
        self.discretization_steps = discretization_steps


    # @abstractmethod
    # def pred_final(
    #     self,
    #     x: D,
    #     t: torch.Tensor,
    #     **kwargs: Any,
    # ) -> D:
    #     raise NotImplementedError("No idea how this would look like for discrete data")


    @torch.no_grad()
    def sample(
        self,
        n: int,
        pbar: bool = True,
        x0: Optional[D] = None,
        **kwargs: Any,
    ) -> DiscreteSample[D]:
        r"""Sample n trajectories from the environment.

        Parameters
        ----------
        n : int
            Number of trajectories to sample.
        pbar : bool, default: True
            Whether to display a progress bar.
        x0 : D, optional
            Initial states to start the trajectories from. If None, samples from :math:`p_0`.
        **kwargs : dict
            Additional keyword arguments to pass to the base model at every timestep (e.g. text
            embedding or class label).

        Returns
        -------
        Sample[D]
            A Sample object containing the sampled trajectories and associated data.
        """
        x, kwargs = self.base_model.sample_p0(n, **kwargs)

        # Set initial state if provided
        if x0 is not None:
            x = x0.to(self.base_model.device)

        x, kwargs = self.base_model.preprocess(x, **kwargs)

        trajectory = [x.to("cpu")]
        log_ps = []
        
        discretization_steps = kwargs.get("discretization_steps", self.discretization_steps)

        # Start at a very small number, instead of 0, to avoid singularities
        t = torch.linspace(1, 1e-5, discretization_steps + 1)
        iterator: Iterable[tuple[int, tuple[Any, Any]]] = enumerate(pairwise(t))
        if pbar:
            iterator = tqdm(iterator, total=discretization_steps)

        for i, (t1, t0) in iterator:
            dt = t1 - t0
            t_curr = t0 * torch.ones(n, device=self.base_model.device)

            # Discrete step of SDE
            x, log_p = self.base_model.reverse(x, t_curr, dt, **kwargs)

            trajectory.append(x.detach().to("cpu"))
            log_ps.append(log_p.detach().to("cpu"))

        sample = self.base_model.postprocess(x)
        rewards, info = self.reward(sample, x, **kwargs)

        rewards = rewards.cpu()
        info = dict_to_device(info, "cpu")
        kwargs = dict_to_device(kwargs, "cpu")
        
        return DiscreteSample(
            sample.to("cpu"),
            x.to("cpu"),
            trajectory,
            t, 
            log_ps,
            rewards,
            info,
            kwargs
        )
