"""Core SIMPL class implementing the EM-style optimisation loop.

This module provides the ``SIMPL`` class, the primary user-facing API.  It
follows scikit-learn conventions: ``__init__`` stores hyperparameters only,
``fit()`` accepts data and runs the EM algorithm, and ``predict()`` decodes new
spike data using the fitted receptive fields.

Each EM iteration proceeds as:

1. **E-step** — Kalman filter/smoother decodes latent positions from spike
   observations.
2. **M-step** — Kernel density estimation re-estimates receptive fields from
   the decoded positions.
3. **Evaluate** — Metrics such as log-likelihood and spatial information are
   computed and stored in an ``xarray.Dataset``.
"""

# Jax, for the majority of the calculations
import os
import shutil
import warnings
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

from simpl import environment, kalman, kde, priors, utils
from simpl._variable_registry import _build_variable_info_dict, _dict_to_dataset

# Early stopping: stop once two consecutive iterations each improve validation bits per spike by
# less than this fraction of the improvement since iteration 0 ...
EARLY_STOP_REL_GAIN = 0.01
# ... and, when priors are learned, the learned priors changed by less than this (in log) over them.
EARLY_STOP_PRIOR_TOL = 0.02


def _has_plateaued(bps_val: np.ndarray, prior_changes: np.ndarray | None = None) -> bool:
    """Early-stopping rule on the validation bits-per-spike history (iteration 0 first).

    True when each of the last two iterations improved on the best previous score by less than
    ``EARLY_STOP_REL_GAIN`` of the improvement since iteration 0 (or not at all) and, if given,
    ``prior_changes`` (absolute log change of the learned priors going into each iteration,
    aligned with ``bps_val``) is below ``EARLY_STOP_PRIOR_TOL`` for both of those iterations.
    """
    b = np.asarray(bps_val, dtype=float)
    k = len(b) - 1
    if k < 2:
        return False

    def small(j):
        gain = b[j] - b[:j].max()
        total = b[: j + 1].max() - b[0]
        return gain <= 0 or gain < EARLY_STOP_REL_GAIN * total

    if not (small(k) and small(k - 1)):
        return False
    if prior_changes is not None:
        changes = np.asarray(prior_changes, dtype=float)[k - 1 : k + 1]
        if not np.all(changes < EARLY_STOP_PRIOR_TOL):
            return False
    return True


class SIMPL:
    def __init__(
        self,
        # Model hyperparameters
        kernel_bandwidth: float | Literal["auto"] = "auto",
        speed_prior: float | Literal["auto", "learn"] | None = "auto",
        behavior_prior: float | Literal["learn"] | None = None,
        # Environment parameters
        is_1D_angular: bool = False,
        bin_size: float | Literal["auto"] = "auto",
        env_pad: float = 0.0,
        env_lims: tuple | None = None,
        # Mask and analysis parameters
        val_frac: float = 0.1,
        speckle_block_size_seconds: float = 1,
        random_seed: int = 0,
        # Device
        use_gpu: bool | str = "if_available",
    ) -> None:
        """Initialise the SIMPL model with hyperparameters only (no data, no computation).

        Call ``fit()`` to provide data and train the model. After fitting, optimised latents,
        receptive fields, metrics and other diagnostics can be found in ``self.results_``
        (an ``xarray.Dataset``). Quick access to the final decoded latent and receptive fields
        is available via ``self.X_`` and ``self.F_``. The ``predict()`` method can decode a
        new set of spikes using the fitted receptive fields, without needing behavioral input.

        Overview
        --------
        SIMPL takes in a dataset of spikes ``Y`` and initial latent estimates ``Xb`` and
        iteratively "redecodes" the latent by:

        1. **M-step** — fitting receptive fields (place fields) via kernel density estimation
           (KDE) from the current latent trajectory and spikes.
        2. **E-step** — running a Kalman filter/smoother on the maximum-likelihood estimates
           derived from spikes and the newly fitted receptive fields to produce an updated
           latent trajectory.

        This procedure is reminiscent of (indeed, theoretically equivalent to, see paper) the
        EM algorithm for latent variable optimisation. Iteration 0 runs the M-step only on the
        behavioral initialisation trajectory ``Xb``. Subsequent iterations alternate E-step and
        M-step.

        Terminology
        -----------
        - **Y** : Spike counts, shape (T, N_neurons). Can be binary (0/1) or integer counts (0/1/2/3...).
        - **Xb** : Behavioral initialisation, shape (T, D). The starting estimate of latent positions,
          typically derived from tracked behavior (e.g. animal position).
        - **Xt** : Ground truth latent positions (if available), shape (T, D). Used for evaluation only.
        - **F** : Receptive fields (place fields), shape (N_neurons, N_bins) — expected spike counts
          per time bin for each neuron as a function of latent position, discretised on the environment grid.
        - **FX** : Expected spike counts along the trajectory, shape (T, N_neurons) — F evaluated at X.

        Parameters
        ----------
        kernel_bandwidth : float or "auto", optional
            The bandwidth of the Gaussian kernel (in the same units as the latent space, e.g.
            meters) used for KDE when fitting receptive fields. Smaller values give sharper
            fields but are noisier; larger values smooth more. ``"auto"`` defaults to the
            multivariate Scott bandwidth estimated from ``Xb``, bounded below by the resolved
            ``bin_size``. By default ``"auto"``.
        speed_prior : float, "auto", "learn", or None, optional
            Prior on agent speed in units of meters per second. This controls the strength of
            the Kalman smoother: a low speed prior constrains the decoded trajectory to be
            smooth, while a high value lets the trajectory follow the spike likelihood more
            closely. ``"auto"`` uses the mean speed of the behavioral trajectory.

            .. warning::
                For many neural datasets with high-speed dynamics, this automatically inferred
                value will be too slow. Set an explicit, larger ``speed_prior`` when the latent
                dynamics are expected to evolve faster than measured behavior.

            Set to None to disable Kalman smoothing and let the trajectory follow the per-bin
            maximum-likelihood estimate independently in each time bin.

            ``"learn"`` learns the speed prior from the data (see Learning the priors, below).
            By default ``"auto"``.
        behavior_prior : float, "learn", or None, optional
            Prior on how far the latent positions can deviate from the behavioral positions,
            in units of meters. This acts as a soft constraint pulling the decoded trajectory
            towards ``Xb``. None means no prior (the latent is free to move anywhere).
            ``"learn"`` learns it from the data (see Learning the priors, below). By default None.
        is_1D_angular : bool, optional
            Whether the latent space is 1D angular/circular (e.g. head direction data in
            radians). If True, angular KDE is used, the Kalman filter wraps its state to
            [-pi, pi) after every predict/update/smooth step, likelihood maps are reduced
            using circular Gaussian moments, and the environment is fixed to [-pi, pi).
            The wrapped Kalman approximation assumes a tight posterior (sigma << 2*pi);
            results may degrade when posterior uncertainty is large relative to the circular
            domain. By default False.
        bin_size : float or "auto", optional
            Spatial bin size for discretising the environment. A positive float is interpreted
            in the same units as the latent space. ``"auto"`` uses 1/25 of the largest final
            environment span, giving approximately 25 bins along its longest dimension. Smaller
            bins give higher resolution but increase computation and memory. By default
            ``"auto"``.
        env_pad : float, optional
            Padding added outside the data bounds when constructing the environment grid. This
            ensures that receptive fields near the boundary of the explored space are not
            clipped. In the same units as the latent space. Must be zero when ``env_lims`` is
            supplied or ``is_1D_angular=True``. By default 0.0.
        env_lims : tuple or None, optional
            Force the environment limits to specific values instead of inferring them from the
            data. Format: ``((min_dim1, min_dim2, ...), (max_dim1, max_dim2, ...))``.
            By default None (auto-inferred from ``Xb``). Mutually exclusive with nonzero
            ``env_pad`` and unavailable when ``is_1D_angular=True``, whose domain is fixed to
            ``[-pi, pi)``.
        val_frac : float, optional
            Fraction of spike observations held out for validation, implemented via a speckled
            (block-structured) mask. Used to compute held-out log-likelihood for monitoring
            overfitting. By default 0.1.
        speckle_block_size_seconds : float, optional
            Temporal size (in seconds) of contiguous blocks in the speckled validation mask. Larger
            blocks give more temporally coherent held-out segments. By default 1.0.
        random_seed : int, optional
            Random seed for reproducibility (controls the spike mask generation).
            By default 0.
        use_gpu : bool or str, optional
            Controls GPU usage. ``True`` forces GPU and raises an error if none is
            available. ``False`` forces CPU even when a GPU is present.
            ``"if_available"`` (default) uses GPU when one is detected, otherwise
            falls back to CPU.

        Learning the priors
        -------------------
        Either or both of ``speed_prior`` and ``behavior_prior`` can be ``"learn"``. A learned
        speed prior starts off (effectively infinite); a learned behavior prior starts tight, at
        3% of the environment's largest span. Before each E-step from iteration 2 onwards the
        learned priors are re-estimated from the previous iteration's Kalman smoother posterior by
        maximising the expected log-likelihood of the latent transitions (in closed form when both
        are learned, or with the behavior prior off; otherwise by a 1-D search with the other
        prior held at its value). Time bins whose decode is an outlier under the leave-one-out
        posterior (chi-squared, 0.999) are left out of this estimate, though not out of decoding.
        How far to move towards the estimate (none, half or all of the way, in log space) is
        chosen on held-out spikes: the latent is re-decoded with the current receptive fields
        for each candidate and the one with the highest validation log-likelihood is kept. The
        likelihood maps are shared, so each candidate costs one Kalman filter/smoother pass.
        Per-iteration values are stored in ``results_`` as ``speed_prior`` and
        ``behavior_prior`` (stored for every fit, learned or fixed), and the final values in
        ``speed_prior_`` and ``behavior_prior_``.
        Learning requires temporal data.

        Examples
        --------
        >>> model = SIMPL(speed_prior=0.4, kernel_bandwidth=0.02, bin_size=0.02)
        >>> model.fit(Y, Xb, time, max_iterations=5)
        >>> print(model.X_.shape)  # decoded latent positions
        >>> print(model.F_.shape)  # fitted receptive fields
        """
        # Model hyperparameters
        self.kernel_bandwidth = kernel_bandwidth
        self.speed_prior = speed_prior
        self.behavior_prior = behavior_prior
        self.is_1D_angular = is_1D_angular

        # Environment config
        self.bin_size = bin_size
        self.env_pad = env_pad
        self.env_lims = env_lims

        # Mask and analysis parameters
        self.val_frac = val_frac
        self.speckle_block_size_seconds = speckle_block_size_seconds
        self.random_seed = random_seed

        # Fitted flag
        self.is_fitted_ = False

        # Device
        self._setup_device(use_gpu)

    # Steps (log space) from the current priors towards their re-estimate tried each iteration
    # when a prior is learned: keep, halfway, all the way.
    _PRIOR_STEPS = (0.0, 0.5, 1.0)

    @property
    def _learn_speed_prior(self) -> bool:
        return isinstance(self.speed_prior, str) and self.speed_prior == "learn"

    @property
    def _learn_behavior_prior(self) -> bool:
        return isinstance(self.behavior_prior, str) and self.behavior_prior == "learn"

    @property
    def _learn_priors(self) -> bool:
        return self._learn_speed_prior or self._learn_behavior_prior

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def fit(
        self,
        Y: np.ndarray,
        Xb: np.ndarray,
        time: np.ndarray | None,
        max_iterations: int = 30,
        trial_boundaries: np.ndarray | None = None,
        align_to_behavior: bool = True,
        resume: bool = False,
        save_full_history: bool = False,
        early_stopping: bool = True,
        verbose: bool = True,
        n_iterations: int | None = None,
    ) -> "SIMPL":
        """Fit the SIMPL model to data.

        This is the main entry point for training. It performs the following steps:

        1. **Setup** — validates inputs, creates the ``Environment`` (spatial discretisation
           grid), sets up the Kalman filter, and builds the speckled validation mask.
        2. **Iteration 0** — runs the M-step only on the behavioral trajectory ``Xb`` to produce
           the initial receptive fields. Prints a data summary and spatial information
           diagnostics (if ``verbose=True``).
        3. **Iterations 1..max_iterations** — alternates E-step (Kalman decoding using current
           receptive fields) and M-step (KDE re-fitting of receptive fields from updated
           trajectory), stopping early once the validation score has plateaued (see
           ``early_stopping``).

        After fitting, results are available via:

        - ``self.X_`` — the decoded latent positions of the returned iteration (the best one
          when ``early_stopping=True``, otherwise the last), shape (T, D).
        - ``self.F_`` — the receptive fields of the returned iteration, shape
          (N_neurons, *env_dims).
        - ``self.best_iteration_`` — the iteration with the highest validation bits per spike;
          ``self.iteration_`` is the last iteration run. ``results_.attrs["returned_iteration"]``
          records which iteration ``X_`` and ``F_`` come from.
        - ``self.results_`` — full ``xarray.Dataset`` with all iterations, metrics, and
          intermediates (receptive fields, trajectories, log-likelihoods, spatial information,
          etc.).
        - ``self.loglikelihoods_`` — per-iteration train/validation log-likelihoods.

        Parameters
        ----------
        Y : np.ndarray, shape (T, N_neurons)
            Spike counts. Can be binary (0/1) or integer-valued. Each row is one time bin,
            each column is one neuron.
        Xb : np.ndarray, shape (T, D)
            Behavioral initialisation positions. This is the starting estimate of the latent
            trajectory, typically the tracked position of the animal. D is the number of
            latent dimensions (e.g. 2 for 2D position).
        time : np.ndarray or None, shape (T,) or None
            Time stamps (in seconds) for each time bin. Values should be uniformly
            increasing (Kalman filter is poorly defined otherwise). ``dt`` is automatically
            inferred as ``median(diff(time))``. If timestamps are unavailable but the final
            recording time is known, construct them with
            ``np.linspace(0, T_end, len(Y))``; the final time is included. If
            None, the data are treated as non-temporal: SIMPL uses ``np.arange(T)`` as a
            placeholder coordinate and disables Kalman smoothing regardless of
            ``speed_prior``.
        max_iterations : int, optional
            Maximum number of EM iterations to train after iteration 0 (exactly this many when
            ``early_stopping=False``). Set to 0 to run only the initial M-step (useful for manual
            iteration control via ``_fit_iteration()``). By default 30.
        trial_boundaries : np.ndarray or None, optional
            Array of indices where new trials start, e.g. ``[0, 1000, 2000]``. The first
            element must be 0. The Kalman filter runs independently within each trial to
            prevent smoothing across trial boundaries (e.g. between separate recording
            sessions). If None, all data is treated as a single trial. By default None.
        align_to_behavior : bool, optional
            If True, linearly align (affine transformation) decoded latent positions to the behavioral
            coordinate system after each iterations E-step. By default True.
        resume : bool, optional
            If True, continue training without re-initialising, from the last iteration run (not
            from the returned best iteration), keeping the best score so far. The ``Y``, ``Xb``,
            and ``time`` arguments are ignored when resuming — training continues on the original
            data. With ``early_stopping=True`` a resumed fit runs at least two iterations.
            By default False.
        save_full_history : bool, optional
            Controls storage of large per-timestep arrays. When False
            (the default), the per-iteration firing rate trajectories ``FX`` are not stored and ``logPYXF_maps`` is
            not stored at all. When True, ``FX`` is stored for every iteration and
            ``logPYXF_maps`` is stored for the last iteration only (due to its huge size).
            Metrics, receptive fields, decoded trajectories, and Kalman outputs are
            unaffected and stored for every iteration regardless. By default False.
        early_stopping : bool, optional
            If True, training stops once two consecutive iterations each improve validation bits
            per spike by less than 1% of the improvement since iteration 0 (and, when priors are
            learned, the learned priors changed by less than 2% over those two iterations), and
            the best iteration (highest validation bits per spike, iteration 0 included) is
            returned. If False, exactly ``max_iterations`` iterations are run and the last is
            returned. By default True.
        verbose : bool or None, optional
            Override the instance-level ``verbose`` setting for this call. If None, uses the
            value set at ``__init__``. By default None.
        n_iterations : int or None, optional
            Deprecated alias of ``max_iterations``. To reproduce the old behaviour of running
            exactly N iterations, use ``max_iterations=N, early_stopping=False``.

        Returns
        -------
        self : SIMPL
            The fitted model instance (for method chaining).

        Raises
        ------
        ValueError
            If Y, Xb, and time have inconsistent shapes, or if the data dimensionality does
            not match the environment.
        RuntimeError
            If ``resume=True`` but the model has not been fitted yet.

        Examples
        --------
        >>> model = SIMPL(speed_prior=0.4)
        >>> model.fit(Y, Xb, time)  # up to 30 iterations, stopping early; returns the best
        >>> print(model.results_)  # xarray Dataset with all iterations

        Run exactly 5 iterations and keep the last (the paper's protocol):

        >>> model.fit(Y, Xb, time, max_iterations=5, early_stopping=False)

        Resume training for more iterations:

        >>> model.fit(Y, Xb, time, max_iterations=3, resume=True)
        """
        if n_iterations is not None:
            warnings.warn(
                "n_iterations is deprecated and will be removed in a future release; use max_iterations "
                "(with early_stopping=False to run exactly that many iterations).",
                FutureWarning,
                stacklevel=2,
            )
            max_iterations = n_iterations
        self.save_full_history_ = save_full_history

        if resume:
            if not self.is_fitted_:
                raise RuntimeError("Cannot resume: model has not been fitted yet. Call fit() first.")
            if max_iterations > 0 and self.results_.attrs.get("returned_iteration", self.iteration_) != self.iteration_:
                self._restore_iteration(self.iteration_)  # continue from the last iteration run
            self._fit_N_iterations(max_iterations, early_stopping=early_stopping, verbose=verbose)
            self.results_["FX_last_iteration"] = _dict_to_dataset(
                {"FX_last_iteration": self._returned_FX()}, self.variable_info_dict_, self.coordinates_dict_
            )["FX_last_iteration"]
            self.X_ = self.E_["X"]
            self.F_ = self.M_["F"].reshape(self.N_neurons_, *self.xF_shape_)
            return self

        self._init_from_data(Y, Xb, time, trial_boundaries, align_to_behavior)

        # ── Run iteration 0 (M-step on behavioral trajectory) ──
        self._run_iteration_zero(verbose)

        # ── Train for up to max_iterations ──
        self._fit_N_iterations(max_iterations, early_stopping=early_stopping, verbose=verbose)

        # ── Attach FX_first_iteration and FX_last_iteration (always, without iteration dim) ──
        self.results_["FX_first_iteration"] = _dict_to_dataset(
            {"FX_first_iteration": self.FX_first_iteration_}, self.variable_info_dict_, self.coordinates_dict_
        )["FX_first_iteration"]
        self.results_["FX_last_iteration"] = _dict_to_dataset(
            {"FX_last_iteration": self._returned_FX()}, self.variable_info_dict_, self.coordinates_dict_
        )["FX_last_iteration"]

        # ── Set convenience attributes ──
        self.X_ = self.E_["X"]
        self.F_ = self.M_["F"].reshape(self.N_neurons_, *self.xF_shape_)
        self.is_fitted_ = True

        # ── Compute baseline iterations if ground truth was registered before fit ──
        if self.ground_truth_available_:
            self._apply_baselines_to_results()

        return self

    def predict(
        self,
        Y: np.ndarray,
        trial_boundaries: np.ndarray | None = None,
    ) -> np.ndarray:
        """Decode latent positions from new spikes using the fitted receptive fields.

        This method uses the receptive fields learned during ``fit()`` (stored in
        ``self.F_``) and a Kalman smoother to decode latent positions from a new set of
        spike observations. No behavioral input is required — the Kalman filter runs with
        zero control input (``U=0``), acting as a pure random-walk smoother constrained
        only by the spike likelihoods and the speed prior.

        The decoded trajectory is returned directly. The full decode results
        (filtered/smoothed means and covariances, log-likelihoods, etc.) are stored as an
        ``xr.Dataset`` in ``self.prediction_results_``.

        !!! important

            The spike data must be binned at the same ``dt`` as the training data (i.e. the
            ``time`` array passed to ``fit()``). The Kalman filter dynamics and receptive
            fields are calibrated to the training ``dt`` (available as ``self.dt_``). Using
            a different bin width will produce incorrect results. If your new data has a
            different temporal resolution, rebin it to match before calling ``predict()``.

        Parameters
        ----------
        Y : np.ndarray, shape (T_new, N_neurons)
            Spike counts for the new data. Must have the same number of neurons as the
            training data, and must be binned at the same ``dt`` as used during ``fit()``.
        trial_boundaries : np.ndarray or None, optional
            Trial start indices for the new data, e.g. ``[0, 500]``. The Kalman filter runs
            independently per trial. If None, all data is a single trial. By default None.

        Returns
        -------
        X_decoded : np.ndarray, shape (T_new, D)
            Decoded latent positions.

        Raises
        ------
        RuntimeError
            If the model has not been fitted yet.
        ValueError
            If the number of neurons in ``Y`` does not match the training data.

        Examples
        --------
        >>> model = SIMPL(speed_prior=0.4)
        >>> model.fit(Y_train, Xb_train, time_train, max_iterations=5)
        >>> X_decoded = model.predict(Y_test)
        >>> sigma = model.prediction_results_["sigma_s"]  # smoothed covariances
        """
        if not self.is_fitted_:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
        if Y.shape[1] != self.N_neurons_:
            raise ValueError(f"Y has {Y.shape[1]} neurons but model was fitted with {self.N_neurons_}")

        Y_jax = jax.device_put(np.asarray(Y, dtype=np.float32), self._jax_device())
        T_new = Y_jax.shape[0]

        trial_boundaries_validated, trial_slices, _, _ = self._validate_trial_boundaries(
            trial_boundaries, T_new, self._jax_device()
        )

        # Decode using fitted receptive fields, no behavior input (mask=None → all spikes)
        E = self._decode(
            Y=Y_jax,
            F=self.F_.reshape(self.N_neurons_, -1),
            trial_boundaries=trial_boundaries_validated,
        )

        X_decoded = np.array(E["mu_s"])

        # Store full decode results as an xr.Dataset
        pred_time = np.arange(T_new) * self.dt_
        pred_coords = {**self.coordinates_dict_, "time": pred_time}
        self.prediction_results_ = _dict_to_dataset(E, self.variable_info_dict_, pred_coords)
        self.prediction_results_.attrs = self._build_dataset_attrs(
            trial_boundaries=trial_boundaries if trial_boundaries is not None else [0],
        )

        return X_decoded

    def analyse_place_fields(self, iterations: int | tuple[int, ...] | list[int] | None = None) -> "SIMPL":
        """Run place field morphology analysis and add results to ``self.results_``.

        Identifies individual place fields in each neuron's receptive field
        using connected-component labelling and computes per-field statistics
        (size, position, roundness, peak firing rate, etc.). Only applicable to
        2D environments.

        This analysis uses scipy and scikit-image and can be slow for large
        neuron counts, which is why it is not run automatically during
        ``fit()``. Results are added to ``self.results_`` in-place.

        Parameters
        ----------
        iterations : int or sequence of int, optional
            Which iterations to analyse. Negative values index from the end of
            the non-negative training iterations (``-1`` = last iteration).
            If None (default), analyses the first and last iterations.

        Returns
        -------
        self : SIMPL
            The model instance (for method chaining).

        Raises
        ------
        RuntimeError
            If the model has not been fitted yet.
        ValueError
            If the environment is not 2D.

        Examples
        --------
        >>> model = SIMPL(speed_prior=0.4)
        >>> model.fit(Y, Xb, time, max_iterations=5)
        >>> model.analyse_place_fields()
        >>> print(model.results_["place_field_count"])
        """
        if not self.is_fitted_:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
        if self.environment_.D != 2:
            raise ValueError("Place field analysis is only supported for 2D environments.")

        training_iterations = [int(e) for e in self.results_.iteration.values if e >= 0]
        if iterations is None:
            iterations = sorted({training_iterations[0], training_iterations[-1]})
        elif np.isscalar(iterations):
            iterations = [int(iterations)]
        iterations = [training_iterations[i] if i < 0 else i for i in iterations]

        pf_datasets = []
        for iteration in iterations:
            F = self.results_["F"].sel(iteration=iteration).values
            F_jax = jnp.array(F)
            pf_data = utils.analyse_place_fields(
                F_jax,
                N_neurons=self.N_neurons_,
                N_PFmax=self.N_PFmax_,
                D=self.D_,
                xF_shape=self.xF_shape_,
                xF=self.xF_,
                dt=self.dt_,
                bin_size=self.environment_.bin_size,
                n_bins=self.N_bins_,
            )
            pf_ds = _dict_to_dataset(pf_data, self.variable_info_dict_, self.coordinates_dict_).expand_dims(
                {"iteration": [iteration]}
            )
            pf_datasets.append(pf_ds)

        merged = xr.concat(pf_datasets, dim="iteration")
        for var in merged.data_vars:
            self.results_[var] = merged[var]

        return self

    def add_baselines(
        self,
        Xt: np.ndarray,
        Ft: np.ndarray | None = None,
        Ft_coords_dict: dict | None = None,
    ) -> "SIMPL":
        """Register ground truth data for baseline comparison.

        Can be called **before** or **after** ``fit()``:

        - **Before fit** — ground truth positions ``Xt`` are stored so that per-iteration
          metrics like ``X_R2`` and ``X_err`` are computed during training. Baseline
          iterations (-1, -2) are computed automatically at the end of ``fit()``.
        - **After fit** — baseline iterations are computed immediately and appended to
          ``self.results_``.

        Two special baseline iterations are created:

        - **Iteration -1 ("best")** — Receptive fields fit via KDE to the *true* positions
          ``Xt``, representing the best KDE model given perfect position knowledge.
        - **Iteration -2 ("exact")** — The exact ground truth fields ``Ft`` are used directly
          (only if provided).

        Parameters
        ----------
        Xt : np.ndarray, shape (T, D)
            Ground truth latent positions. Must have the same number of time bins as the
            training data (if already fitted).
        Ft : np.ndarray or None, optional
            Ground truth receptive fields, shape ``(N_neurons, *spatial_dims)``. These
            are interpolated onto the model's environment grid. By default None.
        Ft_coords_dict : dict or None, optional
            Coordinate arrays for ``Ft``, mapping dimension names to bin centres. Required
            if ``Ft`` is provided. By default None.

        Returns
        -------
        self : SIMPL
            The model instance (for chaining).

        Examples
        --------
        Call before fit to get ground truth metrics during training:

        >>> model = SIMPL()
        >>> model.add_baselines(Xt=Xt, Ft=Ft, Ft_coords_dict={"x": xbins, "y": ybins})
        >>> model.fit(Y, Xb, time, max_iterations=5)
        >>> print(model.results_.X_R2)  # R² vs ground truth, per iteration

        Or call after fit (baseline iterations computed immediately):

        >>> model.fit(Y, Xb, time, max_iterations=5)
        >>> model.add_baselines(Xt=Xt)
        """
        # Store raw arrays (processed later in _apply_baselines_to_results)
        self._Xt_raw = np.asarray(Xt)
        self._Ft_raw = Ft
        self._Ft_coords_dict_raw = Ft_coords_dict
        self.ground_truth_available_ = True

        if self.is_fitted_:
            # Model already fitted — apply immediately
            self._apply_baselines_to_results()

        return self

    def save_results(self, path: str) -> None:
        """Save the results Dataset to a netCDF file.

        The saved file can be loaded back with ``simpl.load_results(path)``, which returns
        an ``xarray.Dataset`` with all iterations, metrics, and fitted variables.

        Parameters
        ----------
        path : str
            File path to save to (typically ending in ``.nc``).
        """
        utils.save_results_to_netcdf(self.results_, path)

    def load(self, path: str | os.PathLike[str]) -> "SIMPL":
        """Load saved results from disk, restoring the model to a previously fitted state.

        This method reads a netCDF file written by ``save_results()`` and uses the
        saved ``Y``, ``Xb``, and ``time`` arrays to set up the model internally
        (equivalent to calling ``fit(..., max_iterations=0)``), then restores the
        fitted fields, decoded trajectory, and E/M step state from the saved
        iterations. After loading, the model can be used for plotting, prediction,
        or resumed training via ``fit(..., resume=True)``.

        .. warning::

            **The constructor hyperparameters must exactly match those used in the
            original training run.** This method does NOT read or override
            hyperparameters from the saved file — it trusts whatever was passed to
            ``__init__``. If any parameter differs (``speed_prior``,
            ``kernel_bandwidth``, ``bin_size``, ``env_pad``, ``env_lims``, ``val_frac``,
            ``random_seed``, etc.), the internal state (Kalman filter, spike mask,
            environment grid) will be inconsistent with the saved results, leading
            to silently incorrect behaviour on resume, predict, or further fitting.

            Copy the exact ``SIMPL(...)`` constructor call from your original
            training script.

        Parameters
        ----------
        path : str or PathLike
            Path to a netCDF file previously written by ``save_results()``.

        Returns
        -------
        self

        Examples
        --------
        >>> # Use the exact same constructor arguments as the original training run
        >>> model = SIMPL(speed_prior=0.4, kernel_bandwidth=0.025, bin_size=0.02)
        >>> model.load("results.nc")
        >>> model.fit(Y, Xb, time, max_iterations=5, resume=True)
        """
        results = utils.load_results(os.fspath(path))

        # Run full setup from saved data (environment, Kalman filter, masks, etc.)
        saved_is_temporal = bool(results.attrs.get("is_temporal", 1))
        self.fit(
            Y=results["Y"].values,
            Xb=results["Xb"].values,
            time=np.asarray(results.coords["time"].values, dtype=float) if saved_is_temporal else None,
            max_iterations=0,
            trial_boundaries=np.atleast_1d(np.asarray(results.attrs.get("trial_boundaries", [0]), dtype=int)),
        )
        device = self._jax_device()

        # Overwrite with saved results, on the model's own coordinates: the spatial grid rebuilt from the
        # saved data can differ in the last bits, and new iterations (outer join) would then double it
        self.results_ = results.assign_coords(
            {k: v for k, v in self.coordinates_dict_.items() if k in results.coords and len(v) == results.sizes[k]}
        )
        self.iteration_ = utils.last_training_iteration(results)
        self.loglikelihoods_ = utils.loglikelihoods_from_results(results)

        # Restore the returned iteration (X_, F_, priors for predict); resume restores the last one
        self.best_iteration_ = self._best_iteration_from_history()
        returned = int(results.attrs.get("returned_iteration", self.iteration_))
        self._restore_iteration(returned)
        self.results_.attrs["returned_iteration"] = returned

        if "FX_first_iteration" in results:
            self.FX_first_iteration_ = jax.device_put(np.asarray(results["FX_first_iteration"].values), device)

        print(
            f"Loaded results from {path} (last iteration {self.iteration_}, returned iteration {returned}). "
            "Use fit(..., resume=True) to continue training."
        )
        return self

    # ──────────────────────────────────────────────────────────────────────────
    # Plotting
    # ──────────────────────────────────────────────────────────────────────────

    def _check_fitted(self):
        if not self.is_fitted_:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")

    def plot_fitting_summary(
        self,
        show_neurons: bool = True,
        **plot_kwargs,
    ) -> np.ndarray:
        """Two-panel summary: bits per spike (left) and mutual information (right).

        Parameters
        ----------
        show_neurons : bool, optional
            Show individual neuron dots for per-neuron metrics. Default: ``True``.
        **plot_kwargs
            Forwarded to the main scatter calls.

        Returns
        -------
        axes : np.ndarray of Axes, shape (2,)
        """
        from simpl.plotting import plot_fitting_summary

        self._check_fitted()
        return plot_fitting_summary(self.results_, show_neurons=show_neurons, **plot_kwargs)

    def plot_latent_trajectory(
        self,
        time_range: float | tuple[float, float] | None = None,
        iterations: int | tuple[int, ...] | None = None,
        include_ground_truth: bool = True,
        **plot_kwargs,
    ) -> np.ndarray:
        """Plot decoded latent trajectory (one subplot per spatial dimension).

        Parameters
        ----------
        time_range : float or tuple, optional
            A float plots that many seconds from the start time. A tuple specifies
            ``(t_start, t_end)`` in seconds. Default: first 120 s.
        iterations : int or tuple of ints, optional
            Which iteration(s) to show.  Negative values index from the end
            (``-1`` = last iteration). Default: ``(0, -1)`` (behavior and
            final iteration).
        include_ground_truth : bool, optional
            Show ``Xt`` as ``"k--"`` if present. Default: ``True``.
        **plot_kwargs
            Forwarded to ``ax.plot``.

        Returns
        -------
        axes : np.ndarray of Axes, shape (D,)
        """
        from simpl.plotting import plot_latent_trajectory

        self._check_fitted()
        return plot_latent_trajectory(
            self.results_,
            time_range=time_range,
            iterations=iterations,
            include_ground_truth=include_ground_truth,
            **plot_kwargs,
        )

    def plot_receptive_fields(
        self,
        iterations: int | tuple[int, ...] | None = None,
        neurons: list[int] | np.ndarray | None = None,
        include_baselines: bool = False,
        sort_by_spatial_information: bool = False,
        max_neurons: int | None = None,
        ncols: int = 4,
        threshold: float = 0,
        **plot_kwargs,
    ) -> np.ndarray:
        """Plot receptive fields for selected neurons.

        Parameters
        ----------
        iterations : int or tuple of int, optional
            Which iteration(s) to show.  Negative values index from the end
            (``-1`` = last iteration).  Default: ``(0, -1)``.
        neurons : array-like, optional
            Subset of neuron indices.  Default: all neurons.
        include_baselines : bool, optional
            Show ground-truth fields (``Ft``) if present, else ``F`` at iteration -1.
            Default: ``False``.
        sort_by_spatial_information : bool, optional
            If ``True``, reorder neurons so that the most spatially informative
            appear first (uses the last training iteration). Default: ``False``.
        max_neurons : int, optional
            If set, plot at most this many neurons.  Combine with
            ``sort_by_spatial_information=True`` to plot only the top-N most
            spatially informative neurons. Default: ``None``.
        ncols : int, optional
            Maximum number of neuron-columns in the grid. Default: 4.
        threshold : float, optional
            Mask receptive-field values below this threshold. Default: 0.
        **plot_kwargs
            Forwarded to ``imshow`` (2-D) or ``plot`` (1-D).

        Returns
        -------
        axes : np.ndarray of Axes
        """
        from simpl.plotting import plot_receptive_fields

        self._check_fitted()
        extent = getattr(self, "environment_", None)
        if extent is not None:
            extent = self.environment_.extent
        return plot_receptive_fields(
            self.results_,
            extent=extent,
            iterations=iterations,
            neurons=neurons,
            include_baselines=include_baselines,
            sort_by_spatial_information=sort_by_spatial_information,
            max_neurons=max_neurons,
            ncols=ncols,
            threshold=threshold,
            **plot_kwargs,
        )

    def plot_all_metrics(
        self,
        show_neurons: bool = True,
        ncols: int = 3,
        **plot_kwargs,
    ) -> np.ndarray:
        """Auto-discover and plot all per-iteration metrics.

        Parameters
        ----------
        show_neurons : bool, optional
            Show individual neuron dots for per-neuron metrics. Default: ``True``.
        ncols : int, optional
            Number of columns in the grid. Default: 3.
        **plot_kwargs
            Forwarded to line/scatter calls.

        Returns
        -------
        axes : np.ndarray of Axes
        """
        from simpl.plotting import plot_all_metrics

        self._check_fitted()
        return plot_all_metrics(self.results_, show_neurons=show_neurons, ncols=ncols, **plot_kwargs)

    def plot_spikes(
        self,
        time_range: tuple[float, float] | None = None,
        neurons: list[int] | np.ndarray | None = None,
        sort_by_spatial_information: bool = False,
        cmap: str = "Greys",
        **plot_kwargs,
    ) -> np.ndarray:
        """Visualise spike counts as a heatmap (time × neurons).

        Parameters
        ----------
        time_range : tuple, optional
            ``(t_start, t_end)`` in seconds.  Default: first 120 s.
        neurons : array-like, optional
            Subset of neuron indices to display. Neurons retain the supplied order
            and are indexed from zero on the displayed y-axis. Default: all neurons.
        sort_by_spatial_information : bool, optional
            If ``True``, reorder neurons so that the most spatially informative
            appear at the top of the heatmap (uses the last training iteration).
            Default: ``False``.
        cmap : str, optional
            Colormap for ``imshow``.  Default: ``"Greys"``.
        **plot_kwargs
            Forwarded to ``ax.imshow``.

        Returns
        -------
        ax : matplotlib Axes
        """
        from simpl.plotting import plot_spikes

        self._check_fitted()
        return plot_spikes(
            self.results_,
            time_range=time_range,
            neurons=neurons,
            sort_by_spatial_information=sort_by_spatial_information,
            cmap=cmap,
            **plot_kwargs,
        )

    def plot_prediction(
        self,
        Xb: np.ndarray | None = None,
        Xt: np.ndarray | None = None,
        time_range: tuple[float, float] | None = None,
        **plot_kwargs,
    ) -> np.ndarray:
        """Plot predicted trajectory from the most recent ``predict()`` call.

        Parameters
        ----------
        Xb : np.ndarray, optional
            Behavioral positions for the prediction window, shape ``(T, D)``.
            Default: ``None``.
        Xt : np.ndarray, optional
            Ground truth positions for the prediction window, shape ``(T, D)``.
            Default: ``None``.
        time_range : tuple, optional
            ``(t_start, t_end)`` in seconds.  Default: full prediction range.
        **plot_kwargs
            Forwarded to ``ax.plot``.

        Returns
        -------
        axes : np.ndarray of Axes, shape (D,)
        """
        from simpl.plotting import plot_prediction

        if not hasattr(self, "prediction_results_"):
            raise RuntimeError("No prediction results. Call predict() first.")
        return plot_prediction(
            self.prediction_results_,
            Xb=Xb,
            Xt=Xt,
            time_range=time_range,
            **plot_kwargs,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Core algorithm
    # ──────────────────────────────────────────────────────────────────────────

    def _E_step(self, Y: jax.Array, F: jax.Array, observations: tuple | None = None) -> dict:
        """E-step: decode latent positions and align to behavior.

        Parameters
        ----------
        Y : jnp.ndarray, shape (T, N_neurons)
            Spike counts.
        F : jnp.ndarray, shape (N_neurons, N_bins)
            Place fields from previous M-step.
        observations : tuple or None
            Precomputed ``_observations(Y, F, spike_mask_)`` (see ``_decode``).

        Returns
        -------
        dict
            E-step results including X (aligned latent positions).
        """
        E = self._decode(
            Y=Y,
            F=F,
            trial_boundaries=self.trial_boundaries_,
            U=self.Xb_,
            mask=self.spike_mask_,
            observations=observations,
        )

        # Manifold alignment (fit-time only)
        self._substatus("decode···  aligning")
        if not self.align_to_behavior_:
            E["X"] = E["mu_s"]
            align_dict = {}
        elif self.is_1D_angular:
            angle, _ = utils.cca_angular(E["mu_s"], self.Xb_)
            E["X"] = utils._wrap_minuspi_pi(E["mu_s"] + angle)
            align_dict = {"intercept": jnp.atleast_1d(angle)}
        else:
            coef, intercept = utils.cca(E["mu_s"], self.Xb_)
            E["X"] = E["mu_s"] @ coef.T + intercept
            align_dict = {"coef": coef, "intercept": intercept}

        E.update(align_dict)
        return E

    def _M_step(self, Y: jax.Array, X: jax.Array) -> dict:
        """M-step: fit receptive fields via KDE.

        Parameters
        ----------
        Y : jnp.ndarray, shape (T, N_neurons)
            Spike counts.
        X : jnp.ndarray, shape (T, D)
            Latent positions.

        Returns
        -------
        dict
            M-step results: F, FX, PX.
        """

        def kde_func(mask):
            return self._kde(
                bins=self.xF_,
                trajectory=X,
                spikes=Y,
                kernel=kde.gaussian_kernel,
                kernel_bandwidth=self.kernel_bandwidth_,
                mask=mask,
                return_position_density=True,
            )

        self._substatus("decode✓ · fit···  tuning curves")
        F, PX = kde_func(self.spike_mask_)
        FX = self._interpolate_firing_rates(X, F)
        return {"F": F, "FX": FX, "PX": PX}

    def _decode(
        self,
        Y: jax.Array,
        F: jax.Array,
        trial_boundaries: np.ndarray,
        U: jax.Array | None = None,
        mask: jax.Array | None = None,
        observations: tuple | None = None,
    ) -> dict:
        """Core decoding: likelihood maps -> Gaussian fit -> Kalman filter/smooth.

        Shared by ``_E_step`` (fit-time) and ``predict`` (inference-time).
        Trial boundary masks and per-trial initial states are computed
        internally from ``trial_boundaries`` and the likelihood modes.

        Parameters
        ----------
        Y : jnp.ndarray, shape (T, N_neurons)
            Spike counts.
        F : jnp.ndarray, shape (N_neurons, N_bins)
            Place fields (flattened spatial dims).
        trial_boundaries : np.ndarray
            Array of indices where new trials start, e.g. ``[0, 1000, 2000]``.
        U : jnp.ndarray or None, shape (T, D)
            Control inputs (Xb at fit-time, None/zeros at predict-time).
        mask : jnp.ndarray or None, shape (T, N_neurons)
            Boolean mask (True = use for likelihood). If None, all spikes are used.
        observations : tuple or None
            ``_observations(Y, F, mask)``, if already computed. They do not depend on the
            dynamics priors, so decodes that differ only in the priors can share them.

        Returns
        -------
        dict
            Decode results including mu_l, mode_l, sigma_l, mu_f, sigma_f, mu_s, sigma_s,
            and optionally logPYXF_maps.
        """
        T = Y.shape[0]
        device = Y.device
        if mask is None:
            mask = jnp.ones_like(Y, dtype=bool)
        if U is None:
            U = jax.device_put(np.zeros((T, self.D_), dtype=np.float32), device)

        _, trial_slices, is_boundary, is_trial_end = self._validate_trial_boundaries(trial_boundaries, T, device)
        store_log_maps = getattr(self, "save_full_history_", False)

        obs = self._observations(Y, F, mask) if observations is None else observations
        if store_log_maps:
            mu_l, mode_l, sigma_l, no_spikes, logPYXF_maps = obs
        else:
            mu_l, mode_l, sigma_l, no_spikes = obs

        # Observation noise (inflated when no spikes)
        observation_noise = jnp.where(
            no_spikes[:, None, None],
            jnp.eye(self.D_) * 1e6,
            sigma_l,
        )

        # Per-trial initial states (mean and covariance of likelihood modes over each trial)
        mu0_all, sigma0_all = self._per_trial_initial_states(
            mode_l,
            trial_slices,
            is_1D_angular=self.is_1D_angular,
        )

        # Single-pass filter and smooth
        self._substatus("decode···  kalman filter")
        mu_f, sigma_f = self.kalman_filter_.filter(
            mu0=mu0_all[0],
            sigma0=sigma0_all[0],
            Y=mode_l,
            U=U,
            R=observation_noise,
            is_boundary=is_boundary,
            mu0_all=mu0_all,
            sigma0_all=sigma0_all,
        )
        self._substatus("decode···  kalman smooth")
        mu_s, sigma_s = self.kalman_filter_.smooth(
            mus_f=mu_f,
            sigmas_f=sigma_f,
            U=U,
            is_trial_end=is_trial_end,
        )

        if self.is_1D_angular:
            mu_s = utils._wrap_minuspi_pi(mu_s)

        E = {
            "mu_l": mu_l,
            "mode_l": mode_l,
            "sigma_l": sigma_l,
            "mu_f": mu_f,
            "sigma_f": sigma_f,
            "mu_s": mu_s,
            "sigma_s": sigma_s,
        }
        if store_log_maps:
            E["logPYXF_maps"] = logPYXF_maps

        return E

    def _observations(self, Y: jax.Array, F: jax.Array, mask: jax.Array) -> tuple:
        """Likelihood maps and their Gaussian fits (batched internally), the input to ``_decode``.

        Returns ``(mu_l, mode_l, sigma_l, no_spikes)``, plus ``logPYXF_maps`` when
        ``save_full_history_``.
        """
        self._substatus("decode···  likelihood")
        return kde.decode_observations(
            self.xF_,
            Y,
            F,
            mask,
            return_log_maps=getattr(self, "save_full_history_", False),
            is_1D_angular=self.is_1D_angular,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Training loop
    # ──────────────────────────────────────────────────────────────────────────

    def _fit_iteration(self) -> None:
        """Run a single iteration of the EM algorithm (E-step then M-step).

        This is the low-level method for manual iteration control. It increments the iteration
        counter, runs the E-step (Kalman decoding — skipped at iteration 0), then the M-step
        (KDE receptive field fitting), and stores the results. The convenience attributes
        ``self.X_`` and ``self.F_`` are updated after each call.

        Must be called after ``fit()`` has been called at least once (at minimum with
        ``max_iterations=0`` to set up all internal state).

        Raises
        ------
        RuntimeError
            If the model has not been initialised via ``fit()`` yet.
        """
        self._fit_iteration_E_step()
        self._fit_iteration_M_step()

    def _fit_iteration_E_step(self, E: dict | None = None) -> None:
        """Increment iteration counter and run the E-step (or adopt a precomputed one, ``E``)."""
        if not hasattr(self, "Y_"):
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")

        self.iteration_ += 1

        if self.iteration_ == 0:
            self.E_ = {"X": self.Xb_}
        elif E is not None:
            self.E_ = E
        else:
            assert self.lastF_ is not None
            self.E_ = self._E_step(Y=self.Y_, F=self.lastF_)

    def _fit_iteration_M_step(self) -> None:
        """Run the M-step, evaluate, and store results."""
        X = self.E_["X"]
        self.M_ = self._M_step(Y=self.Y_, X=X)

        # ── Evaluate and save results ──
        # Compute the streamed train/val log-likelihood scalars once and reuse them for both
        # the loglikelihoods_ table and the per-iteration results dataset (avoids a second
        # full O(T·N) metrics pass).
        ll_data = kde.get_ll_and_bps_splits(self.Y_, self.M_["FX"], self.spike_mask_)
        self._evaluate_iteration(ll_data)
        loglikelihoods = _dict_to_dataset(ll_data, self.variable_info_dict_, self.coordinates_dict_).expand_dims(
            {"iteration": [self.iteration_]}
        )
        self.loglikelihoods_ = xr.concat(
            [self.loglikelihoods_, loglikelihoods],
            dim="iteration",
            data_vars="minimal",
        )

        # ── Store for next iteration ──
        self.lastF_ = self.M_["F"]
        self.lastX_ = self.E_["X"]

        # ── Update convenience attributes ──
        self.X_ = self.E_["X"]
        self.F_ = self.M_["F"].reshape(self.N_neurons_, *self.xF_shape_)

    def _evaluate_iteration(self, ll_data: dict) -> None:
        """Evaluate the current iteration's metrics and append to the results Dataset.

        Computes log-likelihoods, spatial information, place field analysis,
        and (if ground truth is available) R², trajectory error, and field error. The
        results are stored under the current iteration in ``self.results_``.

        Parameters
        ----------
        ll_data : dict
            Pre-computed train/val log-likelihood scalars (``logPYXF``, ``bits_per_spike``,
            …) from ``kde.get_ll_and_bps_splits``. Passed in (rather than recomputed here
            from the full ``(T, N)`` ``FX``) so the streamed log-likelihood pass runs once.
        """
        evals = self._get_metrics(
            X=self.E_["X"],
            F=self.M_["F"],
            Y=None,  # log-likelihoods are supplied via ll_data; skip the recompute in _get_metrics
            FX=None,
            X_prev=self.lastX_,
            F_prev=self.lastF_,
            Xt=self.Xt_,
            Ft=self.Ft_,
            PX=self.M_["PX"],
        )
        iteration_data = {**self.M_, **self.E_, **evals, **ll_data}
        # dynamics priors used for this iteration's E-step (nan = off), learned or fixed
        iteration_data.update(
            speed_prior=np.float64(np.nan if self.speed_prior_ is None else self.speed_prior_),
            behavior_prior=np.float64(np.nan if self.behavior_prior_ is None else self.behavior_prior_),
        )
        if not self.save_full_history_:
            iteration_data.pop("FX", None)
        iteration_data.pop("logPYXF_maps", None)
        results = _dict_to_dataset(iteration_data, self.variable_info_dict_, self.coordinates_dict_).expand_dims(
            {"iteration": [self.iteration_]}
        )
        self.results_ = xr.concat([self.results_, results], dim="iteration", data_vars="minimal", join="outer")

    def _fit_N_iterations(self, N: int, early_stopping: bool = True, verbose: bool = True) -> None:
        """Train for up to N iterations, then return the best (early stopping) or the last iteration.

        With ``early_stopping`` the loop stops once ``_has_plateaued`` holds for the history, and
        at least two iterations have run in this call. Afterwards, with ``early_stopping``, the
        best iteration is restored from ``results_`` (``resume`` restores the last one).
        """
        if N <= 0:
            return
        start = self.iteration_
        early_stopped = False

        if verbose:
            print()
            print(self._TABLE_HEADER)
            self._print_row()
        for _ in range(N):
            try:
                next_iter = self.iteration_ + 1
                self._verbose_iter = next_iter if verbose else None
                E = self._update_priors() if self._learn_priors else None
                self._fit_iteration_E_step(E)
                self._fit_iteration_M_step()
                self._verbose_iter = None
                if verbose:
                    self._print_row()
                if early_stopping and self.iteration_ - start >= 2 and self._plateaued():
                    early_stopped = True
                    break
            except KeyboardInterrupt:
                # Roll back to the last completed iteration: E_, M_ and the priors (the prior
                # search changes them while it tries candidates) may be partly updated.
                self.iteration_ = utils.last_training_iteration(self.results_)
                self._restore_iteration(self.iteration_)
                last_msg = getattr(self, "_last_substatus", "")
                self._verbose_iter = None
                if verbose:
                    step = last_msg.split("  ")[0] if last_msg else ""
                    status = f"{step} · interrupted" if step else "interrupted"
                    self._print_status(next_iter, status)
                    print(flush=True)
                break

        # logPYXF_maps are too large to store per iteration: keep those of the last iteration run
        if self.save_full_history_ and "logPYXF_maps" in self.E_:
            self.results_["logPYXF_maps"] = _dict_to_dataset(
                {"logPYXF_maps": self.E_["logPYXF_maps"]}, self.variable_info_dict_, self.coordinates_dict_
            )["logPYXF_maps"]

        self.best_iteration_ = self._best_iteration_from_history()
        returned = self.best_iteration_ if early_stopping else self.iteration_
        if returned != self.iteration_:
            self._restore_iteration(returned)
        self.results_.attrs["returned_iteration"] = returned
        if verbose:
            if early_stopped:
                self._print_row(" · early stop")
            if returned != self.iteration_:
                print(f"  returning best iteration {returned}")
            self._print_summary()
            print(f"{'━' * self._TABLE_WIDTH}")

    def _bps_val_history(self) -> np.ndarray:
        """Validation bits per spike for training iterations 0..iteration_ (baselines excluded)."""
        bps = self.loglikelihoods_.bits_per_spike_val
        iterations = np.asarray(bps.iteration.values)
        keep = (iterations >= 0) & (iterations <= self.iteration_)
        order = np.argsort(iterations[keep])
        return np.asarray(bps.values, dtype=float)[keep][order]

    def _plateaued(self) -> bool:
        """Apply the early-stopping rule to the history so far."""
        changes = None
        if self._learn_priors and "speed_prior" in self.results_.data_vars:
            iterations = np.arange(self.iteration_ + 1)
            logs = []
            for name, learned in (
                ("speed_prior", self._learn_speed_prior),
                ("behavior_prior", self._learn_behavior_prior),
            ):
                if learned:
                    logs.append(np.log(np.asarray(self.results_[name].sel(iteration=iterations).values, dtype=float)))
            moves = np.max(np.abs(np.diff(np.stack(logs), axis=1)), axis=0)  # change going into iterations 1..k
            changes = np.concatenate([[np.inf], moves])
            changes[1] = np.inf  # iteration 1 has no update: not evidence of settled priors
        return _has_plateaued(self._bps_val_history(), changes)

    def _best_iteration_from_history(self) -> int:
        """The training iteration with the highest validation bits per spike (earliest on ties)."""
        return int(np.nanargmax(self._bps_val_history()))

    def _restore_iteration(self, iteration: int) -> None:
        """Make ``iteration`` the model's current state, rebuilt from ``results_``.

        Sets the outputs (``X_``, ``F_``), the inputs to the next iteration (``E_``, ``M_``,
        ``lastX_``, ``lastF_``) and, when learned, the dynamics priors and Kalman filter. ``M_``
        is left without ``FX``, which ``_returned_FX`` recomputes when needed.
        """
        device = self._jax_device()
        self.E_ = utils.restore_E_step_state(self.results_, iteration, device, self.T_, self.D_)
        self.M_ = utils.restore_M_step_state(self.results_, iteration, self.N_neurons_, self.N_bins_, device)
        self.M_.pop("FX", None)
        self.X_ = self.lastX_ = self.E_["X"]
        self.lastF_ = self.M_["F"]
        self.F_ = self.lastF_.reshape(self.N_neurons_, *self.xF_shape_)
        if self._learn_priors:
            speed, behavior = (
                float(self.results_[v].sel(iteration=iteration)) for v in ("speed_prior", "behavior_prior")
            )
            self.speed_prior_ = None if np.isnan(speed) else speed
            self.behavior_prior_ = None if np.isnan(behavior) else behavior
            self._init_kalman_filter()

    def _returned_FX(self) -> jax.Array:
        """Expected spike counts of the returned iteration (recomputed if not held in memory)."""
        if "FX" in self.M_:
            return self.M_["FX"]
        return self._interpolate_firing_rates(self.E_["X"], self.M_["F"])

    def _update_priors(self) -> dict | None:
        """Re-estimate the dynamics priors before the next E-step and choose the step size.

        Uses the previous E-step's smoother posterior (obtained under the current priors) to
        propose new priors, then, for each step in ``_PRIOR_STEPS``, decodes the latent with the
        current receptive fields ``lastF_`` and scores the validation spikes. The best
        candidate's priors are kept and its decode is returned to be used as this iteration's
        E-step. Returns None (ordinary iteration) when no smoother posterior is available yet.
        """
        E = getattr(self, "E_", None)
        if self.iteration_ < 1 or E is None or any(k not in E for k in ("mu_s", "sigma_s", "sigma_f", "mode_l")):
            return None

        # Computed once: the likelihoods do not depend on the priors, so all candidates share them
        observations = self._observations(self.Y_, self.lastF_, self.spike_mask_)
        self._substatus("priors···  estimate")
        speed_sigma = self.speed_prior_effective_ * self.dt_
        behavior_sigma = self.behavior_prior_ if self.behavior_prior_ is not None else priors.BEHAVIOR_OFF_SIGMA
        outliers = priors.outlier_bins(
            mode_l=E["mode_l"],
            sigma_l=E["sigma_l"],
            no_spikes=observations[3],  # depends on the spikes and mask only, so also holds for E
            mu_s=E["mu_s"],
            sigma_s=E["sigma_s"],
            is_1D_angular=self.is_1D_angular,
        )
        pairs = priors.valid_pairs(self.T_, np.asarray(jax.device_get(self.trial_boundaries_)))
        pairs &= ~(outliers[:-1] | outliers[1:])
        stats = priors.sufficient_statistics(
            mu_s=E["mu_s"],
            sigma_s=E["sigma_s"],
            sigma_f=E["sigma_f"],
            U=np.asarray(jax.device_get(self.Xb_)),
            speed_sigma=speed_sigma,
            behavior_sigma=behavior_sigma,
            pairs=pairs,
            is_1D_angular=self.is_1D_angular,
        )
        speed_target, behavior_target = priors.maximise(
            stats,
            speed_sigma=None if self._learn_speed_prior else speed_sigma,
            behavior_sigma=None if self._learn_behavior_prior else behavior_sigma,
        )

        best = None
        for step in self._PRIOR_STEPS:
            self._substatus(f"priors···  step {step:g}")
            if self._learn_speed_prior:
                self.speed_prior_ = priors.step_towards(speed_sigma, speed_target, step) / self.dt_
            if self._learn_behavior_prior:
                self.behavior_prior_ = priors.step_towards(behavior_sigma, behavior_target, step)
            self._init_kalman_filter()
            E_candidate = self._E_step(Y=self.Y_, F=self.lastF_, observations=observations)
            # mu_s lives in the frame lastF_ was fitted in, so score it before alignment
            FX = self._interpolate_firing_rates(E_candidate["mu_s"], self.lastF_)
            score = float(kde.get_ll_and_bps_splits(self.Y_, FX, self.spike_mask_)["logPYXF_val"])
            if best is None or score > best[0]:  # ties keep the smaller (earlier) step
                best = (score, self.speed_prior_, self.behavior_prior_, E_candidate)

        _, self.speed_prior_, self.behavior_prior_, E_best = best
        self._init_kalman_filter()
        return E_best

    def _run_iteration_zero(self, verbose: bool) -> None:
        """Run iteration 0 (M-step on behavioral trajectory) and print diagnostics."""
        if verbose:
            self._print_header()

        self._fit_iteration()
        self.FX_first_iteration_ = self.M_["FX"]
        self.best_iteration_ = 0

        if verbose:
            print()  # newline after header

            # Warnings
            mi_rate = float(np.array(self.results_.mutual_information.sel(iteration=0)).sum())
            # Compute on-device to avoid copying the full (T, N) matrix back to host.
            active_per_bin = (self.Y_ > 0).sum(axis=1)
            frac_2plus = float(jnp.mean(active_per_bin >= 2))
            if frac_2plus < 0.05:
                print("  ⚠ fewer than 5% of time bins have 2+ active neurons. Try coarsen_dt() or add more neurons.")
            if mi_rate < 1.0:
                print(
                    f"  ⚠ mutual info MI(Y;λ(X)) is very low ({mi_rate:.1f} bits/s). "
                    "Try coarsen_dt() or add more neurons."
                )

    # ──────────────────────────────────────────────────────────────────────────
    # Initialisation
    # ──────────────────────────────────────────────────────────────────────────

    def _init_from_data(self, Y, Xb, time, trial_boundaries, align_to_behavior) -> None:
        """Validate inputs and initialise all internal state from raw data."""
        # ── Validate inputs ──
        if len(Xb.shape) == 1:  # Handle 1D case where Xb is (T,) instead of (T, 1)
            Xb = Xb[:, np.newaxis]
        if Y.shape[0] != Xb.shape[0]:
            raise ValueError(f"Y and Xb must have the same number of time bins (got {Y.shape[0]} and {Xb.shape[0]})")

        self.is_temporal_ = time is not None
        if self.is_temporal_:
            time = np.asarray(time, dtype=float)
        else:
            if self.speed_prior not in (None, "auto"):
                warnings.warn(
                    "time=None was passed, so SIMPL is treating the data as non-temporal. "
                    "Kalman smoothing is disabled and speed_prior is ignored. "
                    "Set speed_prior=None to silence this warning."
                )
            time = np.arange(Y.shape[0], dtype=float)

        if time.ndim != 1:
            raise ValueError(f"time must be a 1D array (got shape {time.shape})")
        if Y.shape[0] != len(time):
            raise ValueError(f"Y and time must have the same length (got {Y.shape[0]} and {len(time)})")
        if self.is_temporal_ and len(time) < 2:
            raise ValueError("time must contain at least 2 samples so dt can be inferred")
        if not np.all(np.isfinite(time)):
            raise ValueError("time must contain only finite values")

        dt = np.diff(time)
        if self.is_temporal_:
            if not np.all(dt > 0):
                raise ValueError("time must be strictly increasing")
            dt_median = np.median(dt)
        else:
            dt_median = 1.0
        if (
            self.is_temporal_
            and self.speed_prior is not None
            and dt_median > 0
            and np.max(np.abs(dt - dt_median)) / dt_median > 0.01
            and trial_boundaries is None
        ):
            warnings.warn(
                f"time is not uniformly spaced (dt varies by more than 1% around the median dt={dt_median:.6g}s). "
                "The Kalman filter assumes a constant dt. Consider using `trial_boundaries` to separate "
                "non-contiguous segments"
            )
        if not 0 < self.val_frac < 1:
            raise ValueError(f"val_frac must be between 0 and 1 (exclusive), got {self.val_frac}")
        if self.speckle_block_size_seconds <= 0:
            raise ValueError(
                "speckle_block_size_seconds must be positive so the held-out mask spans at least one time bin"
            )

        # ── Build environment and extract dimensions ──
        self.D_ = Xb.shape[1]
        self.T_ = Y.shape[0]
        self.N_neurons_ = Y.shape[1]
        self.N_PFmax_ = 20

        if self.is_1D_angular:
            if self.D_ != 1:
                raise ValueError("Circular mode currently supports only 1D latent variables")
            if self.env_lims is not None:
                raise ValueError("env_lims cannot be set when is_1D_angular=True; the domain is fixed to [-pi, pi)")
            if self.env_pad != 0:
                raise ValueError("env_pad must be 0 when is_1D_angular=True; the domain is fixed to [-pi, pi)")

            circular_lims = ((-np.pi,), (np.pi,))
            self.environment_ = environment.Environment(
                Xb, pad=0.0, bin_size=self.bin_size, force_lims=circular_lims, verbose=False
            )
        else:
            if self.env_lims is not None and self.env_pad != 0:
                raise ValueError("env_pad must be 0 when env_lims is set; fixed limits already define the domain")
            self.environment_ = environment.Environment(
                Xb, pad=self.env_pad, bin_size=self.bin_size, force_lims=self.env_lims, verbose=False
            )

        self.bin_size_ = self.environment_.bin_size
        if isinstance(self.kernel_bandwidth, str):
            if self.kernel_bandwidth != "auto":
                raise ValueError("kernel_bandwidth must be 'auto' or a positive finite number")
            self.kernel_bandwidth_ = max(utils._estimate_kernel_bandwidth(Xb), self.bin_size_)
        else:
            self.kernel_bandwidth_ = self.kernel_bandwidth
        if (
            not np.isscalar(self.kernel_bandwidth_)
            or not np.isfinite(self.kernel_bandwidth_)
            or self.kernel_bandwidth_ <= 0
        ):
            raise ValueError("kernel_bandwidth must be 'auto' or a positive finite number")

        if self.D_ != self.environment_.D:
            raise ValueError(f"Data has {self.D_} dimensions but environment has {self.environment_.D}")

        env_lo = np.asarray(self.environment_.lims[0])
        env_hi = np.asarray(self.environment_.lims[1])
        data_lo = Xb.min(axis=0)
        data_hi = Xb.max(axis=0)
        if np.any(data_lo < env_lo) or np.any(data_hi > env_hi):
            warnings.warn(
                f"Behavioural data spans [{data_lo}, {data_hi}] but the environment only covers "
                f"[{env_lo}, {env_hi}]. Positions outside the environment have no matching spatial bins, "
                "which may degrade receptive field estimates and decoding accuracy. "
                "Consider increasing `env_pad` or adjusting `env_lims`."
            )

        # ── Convert data to JAX arrays (on the chosen device) ──
        neurons = np.arange(self.N_neurons_)
        device = self._jax_device()
        # Keep inputs as host NumPy arrays until device_put selects the target.
        # Constructing them with jnp.array first would use JAX's default device,
        # which may differ from ``device`` (notably when use_gpu=False on Metal).
        self.Y_ = jax.device_put(np.asarray(Y, dtype=np.float32), device)
        self.Xb_ = jax.device_put(np.asarray(Xb, dtype=np.float32), device)
        self.time_ = jax.device_put(np.asarray(time, dtype=np.float32), device)
        self.neuron_ = jax.device_put(neurons, device)
        self.dt_ = float(dt_median)

        self.xF_ = jax.device_put(np.asarray(self.environment_.flattened_discretised_coords, dtype=np.float32), device)
        self.xF_shape_ = self.environment_.discrete_env_shape
        self.N_bins_ = len(self.xF_)

        # ── Set up Kalman filter, masks, alignment, coordinates ──
        self._init_infrastructure(trial_boundaries, align_to_behavior)

        # ── Initialise empty results datasets ──
        self.results_ = xr.Dataset(coords={"iteration": np.array([], dtype=int)})
        self.results_.attrs = self._build_dataset_attrs(trial_boundaries=self.trial_boundaries_)
        data_dict = {"Xb": self.Xb_, "Y": self.Y_, "spike_mask": self.spike_mask_}
        self.results_ = xr.merge(
            [self.results_, _dict_to_dataset(data_dict, self.variable_info_dict_, self.coordinates_dict_)],
            compat="override",
        )
        self.loglikelihoods_ = xr.Dataset(coords={"iteration": np.array([], dtype=int)})

        # Preserve ground truth if add_baselines was called before fit
        if not getattr(self, "ground_truth_available_", False):
            self.Xt_ = None
            self.Ft_ = None
            self.ground_truth_available_ = False
        else:
            # Xt_ will be set from raw data in _apply_baselines_to_results after fit
            self.Xt_ = jax.device_put(np.asarray(self._Xt_raw, dtype=np.float32), device)
            self.Ft_ = None  # Ft needs environment grid, processed in _apply_baselines_to_results

        # Data summary is printed after iteration 0 (when spatial info is available)

    def _init_infrastructure(
        self,
        trial_boundaries,
        align_to_behavior=True,
        spike_mask=None,
    ) -> None:
        """Set up Kalman filter, masks, alignment, and coordinate registry.

        Assumes that ``environment_``, ``Y_``, ``Xb_``, ``time_``, ``neuron_``,
        ``dt_``, ``D_``, ``T_``, ``N_neurons_``, ``N_PFmax_``, ``xF_``,
        ``xF_shape_``, and ``N_bins_`` are already set.

        Parameters
        ----------
        trial_boundaries : array-like or None
            Trial boundary indices passed through to ``_validate_trial_boundaries``.
        align_to_behavior : bool
            Whether to align decoded positions to the behavioral trajectory.
        spike_mask : array-like or None
            If provided, use this mask instead of generating a fresh speckled mask.
            Used when loading from saved results.
        """
        device = self._jax_device()
        self.trial_boundaries_, self.trial_slices_, _, _ = self._validate_trial_boundaries(
            trial_boundaries, self.T_, device
        )
        self.block_size_ = max(1, int(np.ceil(self.speckle_block_size_seconds / self.dt_)))
        if spike_mask is None and self.block_size_ >= self.T_:
            raise ValueError(
                "speckle_block_size_seconds must be shorter than the recording duration so both train and "
                f"validation observations remain available (got block_size={self.block_size_} bins for T={self.T_})"
            )

        if isinstance(self.speed_prior, str) and self.speed_prior not in ("auto", "learn"):
            raise ValueError("speed_prior must be 'auto', 'learn', None, or a positive finite number")
        if isinstance(self.behavior_prior, str) and self.behavior_prior != "learn":
            raise ValueError("behavior_prior must be 'learn', None, or a positive finite number")
        if self._learn_priors and not self.is_temporal_:
            raise ValueError("learning the priors ('learn') requires temporal data (time is not None)")
        if not self.is_temporal_:
            self.speed_prior_ = None
        elif self._learn_speed_prior:
            self.speed_prior_ = priors.SPEED_OFF  # start with the speed prior off
        elif self.speed_prior == "auto":
            behavior = np.asarray(jax.device_get(self.Xb_))
            displacement = np.diff(behavior, axis=0)
            if self.is_1D_angular:
                displacement = (displacement + np.pi) % (2 * np.pi) - np.pi
            self.speed_prior_ = float(
                np.mean(np.linalg.norm(displacement, axis=1) / np.diff(np.asarray(jax.device_get(self.time_))))
            )
        else:
            self.speed_prior_ = self.speed_prior
        if self.speed_prior_ is not None and (
            not np.isscalar(self.speed_prior_) or not np.isfinite(self.speed_prior_) or self.speed_prior_ <= 0
        ):
            raise ValueError("speed_prior must be 'auto', 'learn', None, or a positive finite number")
        if self._learn_behavior_prior:  # start tight: 3% of the environment's largest span
            lims = np.asarray(self.environment_.lims, dtype=float)
            self.behavior_prior_ = priors.BEHAVIOR_START_FRACTION * float(np.max(lims[1] - lims[0]))
        else:
            self.behavior_prior_ = self.behavior_prior
        if self.behavior_prior_ is not None and (
            not np.isscalar(self.behavior_prior_) or not np.isfinite(self.behavior_prior_) or self.behavior_prior_ <= 0
        ):
            raise ValueError("behavior_prior must be None or a positive finite number")
        self._init_kalman_filter()

        if spike_mask is not None:
            self.spike_mask_ = jax.device_put(np.asarray(spike_mask, dtype=bool), device)
        else:
            self.spike_mask_ = utils.create_speckled_mask(
                size=(self.T_, self.N_neurons_),
                sparsity=self.val_frac,
                block_size=self.block_size_,
                random_seed=self.random_seed,
                device=device,
            )
            n_train = int(jnp.sum(self.spike_mask_))
            if n_train == 0:
                raise ValueError(
                    "The held-out mask produced an empty train split (no spikes are used for fitting). "
                    "Adjust val_frac or speckle_block_size_seconds."
                )

        if not isinstance(align_to_behavior, (bool, np.bool_)):
            raise TypeError(f"align_to_behavior must be a bool, got {align_to_behavior!r}")
        self.align_to_behavior_ = bool(align_to_behavior)
        self._kde = kde.kde_angular if self.is_1D_angular else kde.kde

        self.lastF_, self.lastX_ = None, None
        self.iteration_ = -1

        # ── Build coordinate system and variable registry ──
        self.dim_ = self.environment_.dim
        self.variable_info_dict_ = _build_variable_info_dict(self.dim_)
        self.coordinates_dict_ = {
            "neuron": self.neuron_,
            "time": self.time_,
            "dim": self.dim_,
            "dim_": self.dim_,
            **self.environment_.coords_dict,
            "place_field": jnp.arange(self.N_PFmax_),
        }

    def _init_kalman_filter(self) -> None:
        """Set up the Kalman filter from prior parameters."""
        # Kalman configuration
        self.speed_prior_requested_ = self.speed_prior
        self.kalman_off_speed_prior_ = 1e10
        speed_prior_effective = (
            self.speed_prior_ if self.is_temporal_ and self.speed_prior_ is not None else self.kalman_off_speed_prior_
        )
        self.speed_prior_effective_ = speed_prior_effective
        speed_sigma = speed_prior_effective * self.dt_

        behavior_sigma = self.behavior_prior_ if self.behavior_prior_ is not None else priors.BEHAVIOR_OFF_SIGMA
        lam = behavior_sigma**2 / (speed_sigma**2 + behavior_sigma**2)
        sigma_eff_square = speed_sigma**2 * behavior_sigma**2 / (speed_sigma**2 + behavior_sigma**2)

        identity = jax.device_put(np.eye(self.D_, dtype=np.float32), self._jax_device())
        F = lam * identity
        B = (1 - lam) * identity
        Q = sigma_eff_square * identity
        H = identity

        self.kalman_filter_ = kalman.KalmanFilter(
            dim_Z=self.D_,
            dim_Y=self.D_,
            dim_U=self.D_,
            F=F,
            B=B,
            Q=Q,
            H=H,
            R=None,
            is_1D_angular=self.is_1D_angular,
            force_cpu=True,  # Kalman almost always faster on CPU due to low per-step compute and GPU kernel overhead
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Display
    # ──────────────────────────────────────────────────────────────────────────

    _STATUS_WIDTH = 30
    _TRAIN_METRIC_WIDTH = 22
    _VAL_METRIC_WIDTH = 7
    _TABLE_HEADER = (
        f"  {'iteration':>9}  {'status':<{_STATUS_WIDTH}}  "
        f"{'bits per spike (train)':>{_TRAIN_METRIC_WIDTH}}  {'(val)':>{_VAL_METRIC_WIDTH}}  "
    )
    _TABLE_WIDTH = len(_TABLE_HEADER)

    @staticmethod
    def _term_width() -> int:
        """Return the terminal width, defaulting to a large value if unavailable."""
        return shutil.get_terminal_size((200, 24)).columns

    def _print_status(self, iteration: int, status: str) -> None:
        """Overwrite the current line with an in-place progress indicator."""
        line = f"\r  {iteration:>9}  {status:<{self._TABLE_WIDTH - 13}}"[: self._TABLE_WIDTH]
        print(line[: self._term_width()], end="", flush=True)

    def _substatus(self, msg: str) -> None:
        """Update the in-place status line if verbose printing is active."""
        if getattr(self, "_verbose_iter", None) is not None:
            self._last_substatus = msg
            self._print_status(self._verbose_iter, msg)

    def _print_row(self, suffix: str = "") -> None:
        """Print a one-line table row for the current iteration's metrics."""
        e = self.iteration_
        bps_train = float(self.loglikelihoods_.bits_per_spike.sel(iteration=e).values)
        bps_val = float(self.loglikelihoods_.bits_per_spike_val.sel(iteration=e).values)

        arrow = "  "
        status = f"{'':>{len('decode✓ · ')}}fit✓" if e == 0 else "decode✓ · fit✓"
        if e > 0:
            prev_bps_val = float(self.loglikelihoods_.bits_per_spike_val.sel(iteration=e - 1).values)
            arrow = " ↑" if bps_val > prev_bps_val else " ↓"
            val_ll = float(self.loglikelihoods_.logPYXF_val.sel(iteration=e).values)
            if val_ll < float(self.loglikelihoods_.logPYXF_val.sel(iteration=0).values):
                status = "decode✓ · fit✓ !val<iter 0"

        row = (
            f"  {e:>9}  {status + suffix:<{self._STATUS_WIDTH}}  "
            f"{bps_train:>{self._TRAIN_METRIC_WIDTH}.3f}  {bps_val:>{self._VAL_METRIC_WIDTH}.3f}{arrow}"
        )
        line = f"\r{row:<{self._TABLE_WIDTH}}"
        print(line[: self._term_width() + 1], flush=True)  # +1 for \r

    def _print_header(self) -> None:
        """Print the banner with data summary (before iteration 0)."""
        env = self.environment_
        duration = float(self.time_[-1] - self.time_[0]) + self.dt_
        grid_str = "x".join(str(s) for s in env.discrete_env_shape)
        total_spikes = int(jnp.sum(self.Y_))
        spike_str = (
            f"{total_spikes / 1_000_000:.1f}M"
            if total_spikes >= 1_000_000
            else f"{total_spikes / 1_000:.1f}K"
            if total_spikes >= 1_000
            else str(total_spikes)
        )
        mean_fr = total_spikes / duration / self.N_neurons_
        empty_frac = float(jnp.mean(jnp.sum(self.Y_, axis=1) == 0)) * 100
        line1 = [
            f"{self.N_neurons_} neurons",
            f"{spike_str} spikes",
            f"mean rate={mean_fr:.1f}Hz",
            f"empty time-bins={empty_frac:.0f}%",
        ]
        line2 = [
            f"env-grid ({grid_str})",
            f"{duration:.1f}s (dt={self.dt_:.2g}s)",
        ]

        def _parameter(name, requested, effective):
            value = "None" if effective is None else f"{effective:.3f}"
            suffix = f" ({requested})" if requested in ("auto", "learn") else ""
            return f"{name}={value}{suffix}"

        line2.append(_parameter("bin_size", self.bin_size, self.bin_size_))
        line3 = [
            _parameter("kernel_bandwidth", self.kernel_bandwidth, self.kernel_bandwidth_),
            _parameter("speed_prior", self.speed_prior, self.speed_prior_),
            _parameter("behavior_prior", self.behavior_prior, self.behavior_prior_),
        ]
        title = f"━━ SIMPL ━━━━━ {self._device_str} "
        print(f"{title}{'━' * (self._TABLE_WIDTH - len(title))}")
        print(" · ".join(line1))
        print(" · ".join(line2))
        print(" · ".join(line3), end="", flush=True)

    def _print_summary(self) -> None:
        """Print the end-of-fitting summary with percentage changes."""
        try:
            bps_0 = float(self.loglikelihoods_.bits_per_spike_val.sel(iteration=0).values)
            returned = int(self.results_.attrs.get("returned_iteration", self.iteration_))
            bps_n = float(self.loglikelihoods_.bits_per_spike_val.sel(iteration=returned).values)
            mi_0 = float(self.results_.mutual_information.sel(iteration=0).sum().values)
            mi_n = float(self.results_.mutual_information.sel(iteration=returned).sum().values)
            bps_pct = (bps_n - bps_0) / abs(bps_0) * 100 if bps_0 != 0 else 0.0
            mi_pct = (mi_n - mi_0) / abs(mi_0) * 100 if mi_0 != 0 else 0.0
            label = "  Finished. "
            pad = " " * len(label)

            def _pct(v):
                return f"{'+' if v >= 0 else ''}{v:.1f}%"

            name_w = len("mutual information MI(Y;X) ")
            bps_name = f"{'bits-per-spike':<{name_w}}"
            mi_name = f"{'mutual information MI(Y;X)':<{name_w}}"
            pct_w = max(len(_pct(bps_pct)), len(_pct(mi_pct)))
            bps = f"{bps_name}{_pct(bps_pct):>{pct_w}} ({bps_0:.3f}→{bps_n:.3f} bits/spike)"
            mi = f"{mi_name}{_pct(mi_pct):>{pct_w}} ({mi_0:.1f}→{mi_n:.1f} bits/s)"
            print()
            print(f"{label}{bps}")
            print(f"{pad}{mi}")
        except Exception:
            print("  Finished.")

    # ──────────────────────────────────────────────────────────────────────────
    # Internal utilities
    # ──────────────────────────────────────────────────────────────────────────

    def _setup_device(self, use_gpu):
        """Resolve the ``use_gpu`` parameter and set ``self.use_gpu_`` / ``self._device_str``."""
        if use_gpu is False:
            # Do not probe the default backend: doing so initialises optional
            # accelerators and emits Metal diagnostics even for CPU-only models.
            self.use_gpu_ = False
            self._device_str = "CPU"
            return
        if use_gpu not in (True, "if_available"):
            raise ValueError(f"use_gpu must be True, False, or 'if_available', got {use_gpu!r}")

        backend = jax.default_backend()
        self._validate_metal_install(backend, jax.__version__, jax.lib.__version__)
        gpu_available = backend in ("gpu", "METAL")
        metal_backend = backend == "METAL"
        if metal_backend and self.is_1D_angular and use_gpu is True:
            warnings.warn(
                "Angular mode (self.is_1D_angular=True) requires FFT which is not supported "
                "on Apple Metal GPU. Falling back to CPU.",
                stacklevel=2,
            )
            self.use_gpu_ = False
        elif metal_backend and self.is_1D_angular:
            self.use_gpu_ = False
        elif use_gpu is True:
            if not gpu_available:
                raise RuntimeError(
                    "use_gpu=True but no GPU is available. "
                    "Install a GPU-enabled JAX build or use use_gpu='if_available'."
                )
            self.use_gpu_ = True
        elif use_gpu == "if_available":
            self.use_gpu_ = gpu_available

        if self.use_gpu_:
            self._device_str = f"GPU ({self._jax_device().device_kind})"
        else:
            self._device_str = "CPU"

    @staticmethod
    def _validate_metal_install(backend: str, jax_version: str, jaxlib_version: str) -> None:
        """Fail early when Metal is active with a JAX version unsupported by SIMPL."""
        supported = jax_version.startswith("0.4.35") and jaxlib_version.startswith("0.4.35")
        if backend == "METAL" and not supported:
            raise RuntimeError(
                "Incompatible JAX Metal installation: found "
                f"jax=={jax_version} and jaxlib=={jaxlib_version}, but SIMPL's Metal extra requires "
                "jax==0.4.35 and jaxlib==0.4.35. Reinstall with "
                "`pip install --force-reinstall 'simpl-neuro[metal]'`."
            )

    def _jax_device(self):
        """Return the JAX device to place arrays on."""
        if self.use_gpu_:
            backend = jax.default_backend()
            return jax.devices("METAL" if backend == "METAL" else "gpu")[0]
        return jax.devices("cpu")[0]

    def _interpolate_firing_rates(self, X: jax.Array, F: jax.Array) -> jax.Array:
        """Nearest-bin lookup of firing rates F at positions X. See ``utils.lookup_firing_rates``."""
        data = _dict_to_dataset({"F": np.array(F), "X": np.array(X)}, self.variable_info_dict_, self.coordinates_dict_)
        return utils.lookup_firing_rates(data.F, data.X)

    def _get_metrics(self, **kwargs) -> dict:
        """Calculate metrics on the current iteration's results. See ``utils.get_iteration_metrics``."""
        return utils.get_iteration_metrics(spike_mask=self.spike_mask_, dt=self.dt_, **kwargs)

    def _apply_baselines_to_results(self) -> None:
        """Process stored ground truth and compute baseline iterations."""
        Xt = self._Xt_raw
        if Xt.shape[0] != self.T_:
            raise ValueError(f"Xt has {Xt.shape[0]} time bins but model was fitted with {self.T_}")

        Xt_jax = jnp.array(Xt)
        self.Xt_ = Xt_jax

        # Store Xt in results
        self.results_ = xr.merge(
            [self.results_, _dict_to_dataset({"Xt": Xt_jax}, self.variable_info_dict_, self.coordinates_dict_)],
            compat="override",
        )

        # Interpolate Ft onto environment grid if provided
        Ft = self._Ft_raw
        Ft_coords_dict = self._Ft_coords_dict_raw
        if Ft is not None and Ft_coords_dict is not None:
            Ft_da = xr.DataArray(
                Ft,
                dims=["neuron", *Ft_coords_dict.keys()],
                coords={"neuron": self.neuron_, **Ft_coords_dict},
            )
            Ft_interp = (
                Ft_da.interp(
                    **self.environment_.coords_dict,
                    method="linear",
                    kwargs={"fill_value": "extrapolate"},
                )
                * self.dt_
            )
            Ft_interp = Ft_interp.transpose("neuron", *self.environment_.dim)
            self.Ft_ = jnp.array(Ft_interp.values).reshape(self.N_neurons_, self.N_bins_)
            self.Ft_ = jnp.where(self.Ft_ < 0, 0, self.Ft_)
            self.results_ = xr.merge(
                [self.results_, _dict_to_dataset({"Ft": self.Ft_}, self.variable_info_dict_, self.coordinates_dict_)],
                compat="override",
            )

        # BEST MODEL: Ft_hat (fit place fields using the true latent positions)
        M_best = self._M_step(self.Y_, self.Xt_)
        E_best = self._E_step(self.Y_, M_best["F"])
        self._append_baseline_iteration(M_best, E_best, iteration_id=-1)

        if self.Ft_ is not None:
            # EXACT MODEL: Ft (use the exact receptive fields)
            M_exact = {
                "F": self.Ft_,
                "FX": self._interpolate_firing_rates(self.Xt_, self.Ft_),
                "PX": M_best["PX"],
            }
            E_exact = self._E_step(self.Y_, self.Ft_)
            self._append_baseline_iteration(M_exact, E_exact, iteration_id=-2)
            self.results_ = self.results_.sortby("iteration")
        else:
            warnings.warn("Exact place fields not provided so baselines against the exact model cannot be calculated.")

        # Backfill F_err for training iterations now that Ft_ is available
        if self.Ft_ is not None and "F_err" in self.results_:
            f_err_vals = np.array(self.results_["F_err"].values, dtype=np.float32)
            for i, ep in enumerate(self.results_.iteration.values):
                if ep >= 0:
                    F_ep = jnp.array(self.results_.F.sel(iteration=ep).values.reshape(self.N_neurons_, self.N_bins_))
                    f_err_vals[i] = float(jnp.mean(jnp.linalg.norm(F_ep - self.Ft_, axis=1)))
            self.results_["F_err"] = xr.DataArray(
                f_err_vals,
                dims=("iteration",),
                coords={"iteration": self.results_.iteration},
                attrs=self.results_["F_err"].attrs,
            )

    def _append_baseline_iteration(self, M: dict, E: dict, iteration_id: int) -> None:
        """Evaluate a baseline model and append it as a single iteration to results."""
        evals = self._get_metrics(
            X=E["X"],
            F=M["F"],
            Y=self.Y_,
            FX=M["FX"],
            X_prev=None,
            F_prev=None,
            Xt=self.Xt_,
            Ft=self.Ft_,
            PX=M["PX"],
        )
        data = {**M, **E, **evals}
        if not self.save_full_history_:
            data.pop("FX", None)
        data.pop("logPYXF_maps", None)
        results = _dict_to_dataset(data, self.variable_info_dict_, self.coordinates_dict_).expand_dims(
            {"iteration": [iteration_id]}
        )
        self.results_ = xr.concat([self.results_, results], dim="iteration", data_vars="minimal", join="outer")

    @staticmethod
    def _validate_trial_boundaries(trial_boundaries, T, device=None):
        """Validate trial boundaries and build boolean masks for the Kalman filter.

        Parameters
        ----------
        trial_boundaries : np.ndarray or None
            Trial start indices, e.g. ``[0, 1000, 2000]``.  If None, treats
            all data as one trial.
        T : int
            Total number of time bins.

        Returns
        -------
        trial_boundaries : np.ndarray
            Validated boundaries array.
        trial_slices : list[slice]
            List of slice objects for each trial.
        is_boundary : jax.Array, shape (T,)
            True at the first timestep of each trial.
        is_trial_end : jax.Array, shape (T,)
            True at the last timestep of each trial.
        """
        if trial_boundaries is None:
            trial_boundaries = np.array([0])
        else:
            trial_boundaries = np.atleast_1d(np.asarray(trial_boundaries, dtype=int))

        if trial_boundaries.size == 0:
            raise ValueError("trial_boundaries must contain at least one boundary (starting at 0)")

        if trial_boundaries[0] != 0:
            raise ValueError("First trial boundary must be 0")
        if trial_boundaries[-1] >= T:
            raise ValueError(f"Last trial boundary must be < T (got {trial_boundaries[-1]} with T={T})")
        if len(trial_boundaries) > 1 and not np.all(np.diff(trial_boundaries) > 0):
            raise ValueError("Trial boundaries must be strictly increasing")

        trial_slices = [slice(trial_boundaries[i], trial_boundaries[i + 1]) for i in range(len(trial_boundaries) - 1)]
        trial_slices.append(slice(trial_boundaries[-1], T))

        is_boundary = np.zeros(T, dtype=bool)
        is_boundary[trial_boundaries] = True
        is_trial_end = np.zeros(T, dtype=bool)
        trial_ends = np.append(trial_boundaries[1:] - 1, T - 1)
        is_trial_end[trial_ends] = True
        return (
            trial_boundaries,
            trial_slices,
            jax.device_put(is_boundary, device),
            jax.device_put(is_trial_end, device),
        )

    @staticmethod
    def _per_trial_initial_states(mode_l, trial_slices, is_1D_angular=False):
        """Compute per-trial initial states from likelihood modes.

        For linear data, the initial mean and covariance are ordinary Euclidean
        moments of the likelihood modes in each trial. For 1-D angular data,
        the mean is circular and the covariance is the mean squared wrapped
        residual around that mean, expressed in radians squared.

        Parameters
        ----------
        mode_l : jax.Array, shape (T, D)
            Likelihood modes at each timestep.
        trial_slices : list[slice]
            Trial boundaries as slices.
        is_1D_angular : bool, optional
            Whether to use circular statistics. Circular initialization
            requires one-dimensional modes. By default False.

        Returns
        -------
        mu0_all : jax.Array, shape (T, D)
            Per-timestep initial means (meaningful only at trial starts).
        sigma0_all : jax.Array, shape (T, D, D)
            Per-timestep initial covariances (meaningful only at trial starts).
        """
        T, D = mode_l.shape
        if is_1D_angular and D != 1:
            raise ValueError(f"Circular trial initialization requires one-dimensional modes, got D={D}")

        mode_np = np.array(mode_l)
        mu0_all = np.zeros((T, D))
        sigma0_all = np.zeros((T, D, D))
        for trial_slice in trial_slices:
            modes = mode_np[trial_slice]
            if is_1D_angular:
                angles = modes[:, 0]
                mean_angle, variance = utils._circular_mean_and_variance_numpy(angles)
                mu = np.asarray(mean_angle)[None]
                sigma = np.asarray(variance)[None, None]
            else:
                mu = modes.mean(axis=0)
                sigma = (1 / len(modes)) * ((modes - mu).T @ (modes - mu))
            mu0_all[trial_slice.start] = mu
            sigma0_all[trial_slice.start] = sigma
        return jax.device_put(mu0_all, mode_l.device), jax.device_put(sigma0_all, mode_l.device)

    def _build_dataset_attrs(self, trial_boundaries) -> dict:
        """Build the standard attrs dict for results datasets."""
        return {
            "env_extent": self.environment_.extent,
            "env_pad": self.environment_.pad,
            "bin_size": self.environment_.bin_size,
            "dt": self.dt_,
            "is_temporal": int(self.is_temporal_),
            "trial_boundaries": trial_boundaries,
            "kernel_bandwidth": self.kernel_bandwidth_,
            "speed_prior": np.nan if self.speed_prior_ is None else self.speed_prior_,
            "behavior_prior": np.nan if self.behavior_prior is None else self.behavior_prior,
            "is_1D_angular": int(self.is_1D_angular),
            "align_to_behavior": int(self.align_to_behavior_),
            "val_frac": self.val_frac,
            "speckle_block_size_seconds": self.speckle_block_size_seconds,
            "save_full_history": int(getattr(self, "save_full_history_", False)),
            "random_seed": self.random_seed,
            "use_gpu": int(self.use_gpu_),
        }


if __name__ == "__main__":
    pass
