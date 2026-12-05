"""Attach an actor optimizer guard without copying or altering upstream PPO."""
from agent.finetune.train_ppo_diffusion_agent import TrainPPODiffusionAgent
from experiments.kl_budget import KLBudgetDiffusion


class KLBudgetAgent(TrainPPODiffusionAgent):
    def __init__(self, cfg):
        super().__init__(cfg)
        if not isinstance(self.model, KLBudgetDiffusion) or self.target_kl is not None:
            raise ValueError("KL-budget agent requires its model and no tempered-KL early stop")
        self.model.attach_optimizer(self.actor_optimizer)
