"""Compatibility adapter for the released BC evaluator's keyword mismatch."""
from model.diffusion.diffusion import DiffusionModel


class BCEvalDiffusion(DiffusionModel):
    def p_mean_var(self, x, t, cond, index=None, deterministic=False):
        # Upstream DiffusionModel.forward passes deterministic, but its own
        # p_mean_var omits that argument. DDPM moments do not depend on it;
        # the upstream forward method itself sets evaluation noise levels.
        return super().p_mean_var(x, t, cond, index=index)
