"""Image landmark likelihood with a latent correspondence and a missed-detection component."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, gammaln, logit


@dataclass(frozen=True)
class LandmarkNoise:
    intercept: float
    logit_gain: float
    sigma_px: float
    dof: float
    dimension: int = 2

    def terms(self, score, square_px, area):
        # The 2-D Student density at zero is independent of the degrees of freedom.
        log_odds = self.intercept + self.logit_gain * logit(np.clip(score, 1e-7, 1 - 1e-7))
        d = self.dimension
        log_normalization = (
            gammaln((self.dof + d) / 2)
            - gammaln(self.dof / 2)
            - d / 2 * np.log(self.dof * np.pi * self.sigma_px**2)
        )
        peak = log_odds + np.log(area) + log_normalization
        tail = -0.5 * (self.dof + d) * np.log1p(square_px / (self.dof * self.sigma_px**2))
        return log_odds, peak, tail

    def residual(self, delta, score, in_front, area):
        """Square norm equals twice the marginal log likelihood lost relative to a perfect hit."""
        square = np.einsum("ij,ij->i", delta, delta)
        _, peak, tail = self.terms(score, square, area)
        hit = np.where(in_front, peak + tail, -np.inf)
        loss = 2 * np.maximum(0, np.logaddexp(0, peak) - np.logaddexp(0, hit))
        # Keeping x/y components preserves the two independent tangent directions at a match.
        ratio = expit(peak) * (self.dof + self.dimension) / (self.dof * self.sigma_px**2)
        factor = np.sqrt(np.divide(loss, square, out=ratio.copy(), where=square > 1e-12))
        residual = delta * factor[:, None]
        residual[~in_front] = 0
        residual[~in_front, 0] = np.sqrt(loss[~in_front])
        return residual, expit(hit)
