"""Learning SIMPL's two dynamics priors from data.

SIMPL's latent dynamics combine a speed prior (random walk, per-step standard deviation
``sigma_v = speed_prior * dt``) and a behavior prior (tether to the behavioral trajectory ``u``,
standard deviation ``sigma_b``). Their product gives the linear-Gaussian transition used by the
Kalman filter::

    x_t = lam * x_{t-1} + (1 - lam) * u_t + eps_t,    eps_t ~ N(0, q I)
    lam = sigma_b^2 / (sigma_v^2 + sigma_b^2),         q = sigma_v^2 sigma_b^2 / (sigma_v^2 + sigma_b^2)

Given the Kalman smoother's posterior, the expected complete-data log-likelihood of the
transitions depends on three sufficient statistics (with ``r_t = x_t - u_t``,
``w_t = x_{t-1} - u_t``)::

    E[r.w],  E[w.w],  E[r.r]

and is maximised in closed form by ``lam = E[r.w] / E[w.w]`` and
``q = (E[r.r] - 2 lam E[r.w] + lam^2 E[w.w]) / n`` (``= (E[r.r] - lam E[r.w]) / n`` at that
``lam``). Inverting the parameterisation gives ``sigma_v^2 = q / lam`` and
``sigma_b^2 = q / (1 - lam)``.

Time bins whose observation is an outlier relative to the leave-one-out posterior (a decode
far from where the rest of the trajectory says the latent should be) are excluded from the
statistics, because a few such jumps would otherwise inflate the variance estimates. The
exclusion applies only to the prior update; decoding itself is unchanged.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2

# A behavior prior at or above this is treated as "off" (matches SIMPL's behavior_prior=None).
BEHAVIOR_OFF_SIGMA = 1e6
# Starting speed prior (per second) when it is learned: effectively off.
SPEED_OFF = 1e4
# Starting behavior prior when it is learned, as a fraction of the environment's largest span.
BEHAVIOR_START_FRACTION = 0.03
# Bound on lam so both priors stay finite.
_LAM_EPS = 1e-12
# Smallest variance (squared position units) allowed in the outlier test's covariances (a 1e-6 std).
_MIN_VARIANCE = 1e-12


def _wrap(x: np.ndarray, is_1D_angular: bool) -> np.ndarray:
    return (x + np.pi) % (2 * np.pi) - np.pi if is_1D_angular else x


def _floor_eigenvalues(S: np.ndarray, floor: float = _MIN_VARIANCE) -> np.ndarray:
    """Symmetrise a stack of covariances (T, D, D) and raise their eigenvalues to at least ``floor``."""
    S = 0.5 * (S + np.swapaxes(S, -1, -2))
    w, V = np.linalg.eigh(S)
    return (V * np.maximum(w, floor)[..., None, :]) @ np.swapaxes(V, -1, -2)


def transition_parameters(speed_sigma: float, behavior_sigma: float) -> tuple[float, float]:
    """Return ``(lam, q)`` for per-step speed and behavior standard deviations."""
    v2, b2 = speed_sigma**2, behavior_sigma**2
    return b2 / (v2 + b2), v2 * b2 / (v2 + b2)


def valid_pairs(T: int, trial_boundaries: np.ndarray) -> np.ndarray:
    """Boolean mask over the ``T - 1`` transitions ``(t-1, t)``; False where ``t`` starts a new trial."""
    valid = np.ones(T - 1, dtype=bool)
    starts = np.asarray(trial_boundaries, dtype=int)
    starts = starts[(starts > 0) & (starts < T)]
    valid[starts - 1] = False
    return valid


def outlier_bins(
    mode_l: np.ndarray,
    sigma_l: np.ndarray,
    no_spikes: np.ndarray,
    mu_s: np.ndarray,
    sigma_s: np.ndarray,
    threshold: float = 0.999,
    is_1D_angular: bool = False,
) -> np.ndarray:
    """Flag time bins whose observation is inconsistent with the leave-one-out posterior.

    The smoothed posterior ``N(mu_s, sigma_s)`` already includes observation ``y_t = mode_l[t]``
    (covariance ``R_t = sigma_l[t]``). Removing it exactly gives the leave-one-out posterior::

        S_loo^-1 = S_s^-1 - R^-1,    m_loo = S_loo (S_s^-1 mu_s - R^-1 y)

    and ``z^2 = (y - m_loo)^T (R + S_loo)^-1 (y - m_loo)`` is chi-squared with D degrees of
    freedom under the model. Bins above the ``threshold`` quantile are flagged. Bins without
    spikes carry no observation and are never flagged.

    Returns
    -------
    np.ndarray of bool, shape (T,)
    """
    mu_s = np.asarray(mu_s, np.float64)
    sigma_s = np.asarray(sigma_s, np.float64)
    T, D = mu_s.shape
    y = mu_s + _wrap(np.asarray(mode_l, np.float64) - mu_s, is_1D_angular)
    R = np.asarray(sigma_l, np.float64)
    no_spikes = np.asarray(no_spikes, dtype=bool)
    R = np.where(no_spikes[:, None, None], np.eye(D) * 1e6, R)
    # A likelihood on a single bin makes sigma_l (and the smoothed covariance pinned to it)
    # singular, or slightly indefinite in float32: floor the eigenvalues so both can be inverted.
    R, sigma_s = _floor_eigenvalues(R), _floor_eigenvalues(sigma_s)
    P_s, P_r = np.linalg.inv(sigma_s), np.linalg.inv(R)
    P_loo = P_s - P_r
    ok = np.all(np.linalg.eigvalsh(P_loo) > 0, axis=1)
    P_loo = np.where(ok[:, None, None], P_loo, P_s)  # numerical fallback: use the smoothed posterior
    S_loo = np.linalg.inv(P_loo)
    m_loo = np.einsum("tij,tj->ti", S_loo, np.einsum("tij,tj->ti", P_s, mu_s) - np.einsum("tij,tj->ti", P_r, y))
    m_loo = np.where(ok[:, None], m_loo, mu_s)
    d = y - m_loo
    z2 = np.einsum("ti,tij,tj->t", d, np.linalg.inv(R + S_loo), d)
    return (z2 > chi2.ppf(threshold, D)) & ~no_spikes


def sufficient_statistics(
    mu_s: np.ndarray,
    sigma_s: np.ndarray,
    sigma_f: np.ndarray,
    U: np.ndarray,
    speed_sigma: float,
    behavior_sigma: float,
    pairs: np.ndarray,
    is_1D_angular: bool = False,
) -> tuple[float, float, float, int]:
    """Expected transition statistics ``(E[r.w], E[w.w], E[r.r], n)`` under the smoother posterior.

    ``speed_sigma`` and ``behavior_sigma`` are the per-step priors used for the smoothing pass
    that produced ``mu_s, sigma_s, sigma_f``; they are needed for the lag-one posterior
    cross-covariance ``Cov(x_t, x_{t-1}) = sigma_s[t] J[t-1]^T`` with the RTS gain
    ``J = lam sigma_f (lam^2 sigma_f + q I)^-1``. ``pairs`` selects the transitions used.
    """
    mu = np.asarray(mu_s, np.float64)
    Ss = np.asarray(sigma_s, np.float64)
    Sf = np.asarray(sigma_f, np.float64)
    U = np.asarray(U, np.float64)
    D = mu.shape[1]
    lam, q = transition_parameters(speed_sigma, behavior_sigma)
    P = lam**2 * Sf[:-1] + q * np.eye(D)
    J = lam * Sf[:-1] @ np.linalg.inv(P)
    cross = np.einsum("tij,tji->t", Ss[1:], J)  # tr(Cov(x_t, x_{t-1}))
    r = _wrap(mu[1:] - U[1:], is_1D_angular)
    w = _wrap(mu[:-1] - U[1:], is_1D_angular)
    tr1 = np.trace(Ss[1:], axis1=1, axis2=2)
    tr0 = np.trace(Ss[:-1], axis1=1, axis2=2)
    pairs = np.asarray(pairs, dtype=bool)
    Erw = float(((r * w).sum(1) + cross)[pairs].sum())
    Eww = float(((w * w).sum(1) + tr0)[pairs].sum())
    Err = float(((r * r).sum(1) + tr1)[pairs].sum())
    return Erw, Eww, Err, int(pairs.sum()) * D


def expected_log_likelihood(stats: tuple[float, float, float, int], speed_sigma: float, behavior_sigma: float) -> float:
    """Expected transition log-likelihood (up to a constant) for per-step priors."""
    Erw, Eww, Err, n = stats
    lam, q = transition_parameters(speed_sigma, behavior_sigma)
    return float(-0.5 * n * np.log(q) - 0.5 * (Err - 2 * lam * Erw + lam**2 * Eww) / q)


def maximise(
    stats: tuple[float, float, float, int],
    speed_sigma: float | None = None,
    behavior_sigma: float | None = None,
) -> tuple[float, float]:
    """Maximise the expected transition log-likelihood over the priors that are not given.

    Pass a value for a prior to hold it fixed (``behavior_sigma >= BEHAVIOR_OFF_SIGMA`` means
    the behavior prior is off). Both free: closed form, ``lam = E[r.w] / E[w.w]``,
    ``q = (E[r.r] - 2 lam E[r.w] + lam^2 E[w.w]) / n``. Speed free with the behavior prior off:
    closed form, ``q = E||x_t - x_{t-1}||^2 / n``. Otherwise a bounded 1-D search in log space.
    Returns per-step ``(speed_sigma, behavior_sigma)``, with ``behavior_sigma`` capped at
    ``BEHAVIOR_OFF_SIGMA``.
    """
    Erw, Eww, Err, n = stats
    if n == 0 or Eww <= 0:
        raise ValueError("no valid transitions to estimate the priors from")
    if speed_sigma is not None and behavior_sigma is not None:
        return float(speed_sigma), float(behavior_sigma)
    if speed_sigma is None and behavior_sigma is None:
        lam = float(np.clip(Erw / Eww, _LAM_EPS, 1 - _LAM_EPS))
        q = max((Err - 2 * lam * Erw + lam**2 * Eww) / n, 1e-300)
        return float(np.sqrt(q / lam)), float(min(np.sqrt(q / (1 - lam)), BEHAVIOR_OFF_SIGMA))
    if speed_sigma is None and behavior_sigma >= BEHAVIOR_OFF_SIGMA:
        return float(np.sqrt(max((Err - 2 * Erw + Eww) / n, 1e-300))), float(behavior_sigma)

    from scipy.optimize import minimize_scalar

    scale = np.sqrt(max(Err, Eww) / n)  # bracket the search around the latent's own spread
    bounds = (np.log(scale) - 30, min(np.log(scale) + 30, np.log(BEHAVIOR_OFF_SIGMA)))
    if speed_sigma is None:

        def objective(log_sigma):
            return -expected_log_likelihood(stats, np.exp(log_sigma), behavior_sigma)
    else:

        def objective(log_sigma):
            return -expected_log_likelihood(stats, speed_sigma, np.exp(log_sigma))

    best = float(np.exp(minimize_scalar(objective, bounds=bounds, method="bounded").x))
    return (best, float(behavior_sigma)) if speed_sigma is None else (float(speed_sigma), best)


def step_towards(current: float, proposal: float, step: float) -> float:
    """Move ``step`` of the way from ``current`` to ``proposal`` in log space (0 = stay, 1 = proposal)."""
    return float(np.exp(np.log(current) + step * (np.log(proposal) - np.log(current))))
