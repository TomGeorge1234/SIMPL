"""Tests for learning the dynamics priors (simpl.priors and SIMPL(speed_prior/behavior_prior="learn"))."""

import jax.numpy as jnp
import numpy as np
import pytest

from simpl import priors


def _simulate(T, D, speed_sigma, behavior_sigma, seed=0):
    """Tethered random walk x_t = lam x_{t-1} + (1 - lam) u_t + eps_t around a smooth u."""
    rng = np.random.default_rng(seed)
    lam, q = priors.transition_parameters(speed_sigma, behavior_sigma)
    U = np.cumsum(rng.normal(0, 0.01, (T, D)), axis=0)
    X = np.zeros((T, D))
    X[0] = U[0]
    for t in range(1, T):
        X[t] = lam * X[t - 1] + (1 - lam) * U[t] + rng.normal(0, np.sqrt(q), D)
    return X, U


class TestClosedForm:
    @pytest.mark.parametrize("speed_sigma,behavior_sigma", [(0.02, 0.05), (0.05, 0.02), (0.01, 0.3)])
    def test_recovers_true_priors_from_known_states(self, speed_sigma, behavior_sigma):
        T, D = 40_000, 2
        X, U = _simulate(T, D, speed_sigma, behavior_sigma)
        tiny = np.broadcast_to(np.eye(D) * 1e-12, (T, D, D))  # states known exactly
        stats = priors.sufficient_statistics(
            X, tiny, tiny, U, speed_sigma=0.1, behavior_sigma=0.1, pairs=np.ones(T - 1, bool)
        )
        speed_hat, behavior_hat = priors.maximise(stats)
        assert speed_hat == pytest.approx(speed_sigma, rel=0.05)
        assert behavior_hat == pytest.approx(behavior_sigma, rel=0.1)

    def test_maximise_is_the_maximum(self):
        T, D = 5_000, 2
        X, U = _simulate(T, D, 0.03, 0.05, seed=1)
        tiny = np.broadcast_to(np.eye(D) * 1e-12, (T, D, D))
        stats = priors.sufficient_statistics(X, tiny, tiny, U, 0.1, 0.1, np.ones(T - 1, bool))
        Erw, Eww, Err, n = stats

        def ell(v, b):
            lam, q = priors.transition_parameters(v, b)
            return -0.5 * n * np.log(q) - 0.5 * (Err - 2 * lam * Erw + lam**2 * Eww) / q

        v, b = priors.maximise(stats)
        for dv, db in [(1.05, 1), (0.95, 1), (1, 1.05), (1, 0.95)]:
            assert ell(v, b) >= ell(v * dv, b * db)

    def test_untethered_walk_switches_behavior_prior_off(self):
        rng = np.random.default_rng(2)
        T, D = 20_000, 2
        X = np.cumsum(rng.normal(0, 0.02, (T, D)), axis=0)
        U = np.zeros((T, D))
        tiny = np.broadcast_to(np.eye(D) * 1e-12, (T, D, D))
        stats = priors.sufficient_statistics(X, tiny, tiny, U, 0.1, 0.1, np.ones(T - 1, bool))
        speed_hat, behavior_hat = priors.maximise(stats)
        assert speed_hat == pytest.approx(0.02, rel=0.05)
        assert behavior_hat > 50 * speed_hat  # tether only as tight as the walk's own spread

    def test_one_prior_fixed(self):
        T, D = 40_000, 2
        X, U = _simulate(T, D, 0.02, 0.05, seed=3)
        tiny = np.broadcast_to(np.eye(D) * 1e-12, (T, D, D))
        stats = priors.sufficient_statistics(X, tiny, tiny, U, 0.1, 0.1, np.ones(T - 1, bool))
        v, b = priors.maximise(stats, behavior_sigma=0.05)
        assert b == 0.05 and v == pytest.approx(0.02, rel=0.05)
        v, b = priors.maximise(stats, speed_sigma=0.02)
        assert v == 0.02 and b == pytest.approx(0.05, rel=0.1)

    def test_step_towards(self):
        assert priors.step_towards(1.0, 100.0, 0.0) == pytest.approx(1.0)
        assert priors.step_towards(1.0, 100.0, 0.5) == pytest.approx(10.0)
        assert priors.step_towards(1.0, 100.0, 1.0) == pytest.approx(100.0)

    def test_valid_pairs_drops_trial_starts(self):
        v = priors.valid_pairs(10, np.array([0, 4, 7]))
        assert v.shape == (9,)
        assert list(np.where(~v)[0]) == [3, 6]


class TestOutliers:
    def test_flags_inconsistent_decode_only(self):
        T, D = 200, 2
        mu = np.zeros((T, D))
        R = np.broadcast_to(np.eye(D) * 0.01, (T, D, D)).copy()
        y = mu.copy()
        y[50] = [5.0, 5.0]  # far from where the neighbours put the latent
        # posterior covariance that includes the observation: (P_prior + R^-1)^-1 with prior var 0.01
        Ss = np.broadcast_to(np.eye(D) * 0.005, (T, D, D)).copy()
        no_spikes = np.zeros(T, bool)
        no_spikes[120] = True
        y[120] = [9.0, 9.0]  # no-spike bins carry no observation and are never flagged
        bad = priors.outlier_bins(y, R, no_spikes, mu, Ss)
        assert bad[50] and not bad[120]
        assert bad.sum() == 1

    def test_singular_covariances_do_not_crash(self):
        T, D = 20, 2
        mu = np.zeros((T, D))
        y = mu.copy()
        R = np.broadcast_to(np.eye(D) * 0.01, (T, D, D)).copy()
        Ss = np.broadcast_to(np.eye(D) * 0.005, (T, D, D)).copy()
        R[5] = Ss[5] = 0.0  # likelihood on a single bin: exact observation, smoother pinned to it
        R[7] = np.diag([0.01, -1e-9])  # float32 round-off: slightly negative eigenvalue
        with np.errstate(all="raise"):
            bad = priors.outlier_bins(y, R, np.zeros(T, bool), mu, Ss)
        assert not bad.any()  # the observations agree with the posterior
        y[5] = [1.0, 1.0]
        assert priors.outlier_bins(y, R, np.zeros(T, bool), mu, Ss)[5]

    def test_angular_wraps(self):
        T = 50
        mu = np.full((T, 1), np.pi - 0.01)
        y = np.full((T, 1), -np.pi + 0.01)  # 0.02 rad away across the wrap
        R = np.full((T, 1, 1), 0.01)
        Ss = np.full((T, 1, 1), 0.005)
        assert not priors.outlier_bins(y, R, np.zeros(T, bool), mu, Ss, is_1D_angular=True).any()


class TestSIMPLLearnPriors:
    @pytest.fixture(scope="class")
    def data(self, demo_data):
        N = 3000
        return demo_data["Y"][:N, :20], demo_data["Xb"][:N], demo_data["time"][:N]

    def test_learns_both_and_records_them(self, data):
        from simpl.simpl import SIMPL

        Y, Xb, time = data
        model = SIMPL(speed_prior="learn", behavior_prior="learn", use_gpu=False)
        model.fit(Y, Xb, time, max_iterations=4, early_stopping=False, verbose=False)
        r = model.results_
        speeds = r.speed_prior.sel(iteration=[0, 1, 2, 3, 4]).values
        behaviors = r.behavior_prior.sel(iteration=[0, 1, 2, 3, 4]).values
        span = float(np.max(np.subtract(model.environment_.lims[1], model.environment_.lims[0])))
        # starts: speed off, behavior tight; no update until a smoother posterior exists
        assert speeds[0] == speeds[1] == priors.SPEED_OFF
        assert behaviors[0] == behaviors[1] == pytest.approx(priors.BEHAVIOR_START_FRACTION * span)
        assert model.speed_prior_ == pytest.approx(speeds[-1]) and model.behavior_prior_ == pytest.approx(behaviors[-1])
        assert np.all(np.isfinite(speeds)) and np.all(speeds > 0)
        assert model.speed_prior_ < priors.SPEED_OFF  # the data switch the speed prior on

    def test_stored_priors_are_the_ones_each_iteration_decoded_with(self, data):
        from simpl.simpl import SIMPL

        Y, Xb, time = data
        model = SIMPL(speed_prior="learn", behavior_prior="learn", use_gpu=False)
        model.fit(Y, Xb, time, max_iterations=3, early_stopping=False, verbose=False)
        r = model.results_
        for k in (2, 3):  # iterations whose priors were chosen by the prior search
            model.speed_prior_ = float(r.speed_prior.sel(iteration=k))
            model.behavior_prior_ = float(r.behavior_prior.sel(iteration=k))
            model._init_kalman_filter()
            F_previous = jnp.asarray(r.F.sel(iteration=k - 1).values.reshape(model.N_neurons_, -1))
            X = np.asarray(model._E_step(Y=model.Y_, F=F_previous)["X"])
            np.testing.assert_allclose(X, r.X.sel(iteration=k).values, atol=1e-5)

    def test_angular(self):
        from simpl.simpl import SIMPL

        rng = np.random.default_rng(42)
        T, N_neurons = 2000, 15
        time = np.arange(T) * 0.02
        Xb = np.linspace(-np.pi, np.pi, T, endpoint=False)[:, None]
        preferred = np.linspace(-np.pi, np.pi, N_neurons, endpoint=False)
        Y = rng.poisson(np.exp(3 * np.cos(Xb - preferred[None, :])) * 0.02)
        model = SIMPL(is_1D_angular=True, bin_size=np.pi / 32, kernel_bandwidth=0.3, speed_prior="learn", use_gpu=False)
        model.fit(Y, Xb, time, max_iterations=4, early_stopping=False, verbose=False)
        speeds = model.results_.speed_prior.values
        assert np.all(np.isfinite(speeds)) and np.all(speeds > 0)
        assert model.speed_prior_ < priors.SPEED_OFF  # the wrapped statistics switch the speed prior on
        assert np.all(np.isfinite(model.results_.X.values))

    def test_trial_boundaries(self, data):
        """Learning runs with several trials (the transitions between them are dropped: see valid_pairs)."""
        from simpl.simpl import SIMPL

        Y, Xb, time = data
        model = SIMPL(speed_prior="learn", behavior_prior="learn", use_gpu=False)
        model.fit(Y, Xb, time, max_iterations=3, early_stopping=False, trial_boundaries=[0, 1500], verbose=False)
        for name in ("speed_prior", "behavior_prior"):
            values = model.results_[name].values
            assert np.all(np.isfinite(values)) and np.all(values > 0)

    def test_learn_one_keeps_the_other_fixed(self, data):
        from simpl.simpl import SIMPL

        Y, Xb, time = data
        m1 = SIMPL(speed_prior="learn", behavior_prior=None, use_gpu=False)
        m1.fit(Y, Xb, time, max_iterations=3, early_stopping=False, verbose=False)
        assert m1.behavior_prior_ is None
        assert np.all(np.isnan(m1.results_.behavior_prior.values))
        m2 = SIMPL(speed_prior=0.3, behavior_prior="learn", use_gpu=False)
        m2.fit(Y, Xb, time, max_iterations=3, early_stopping=False, verbose=False)
        assert m2.speed_prior_ == 0.3
        assert np.all(m2.results_.speed_prior.values == 0.3)

    def test_fixed_priors_unchanged_by_default(self, data):
        from simpl.simpl import SIMPL

        Y, Xb, time = data
        model = SIMPL(speed_prior=0.3, behavior_prior=0.05, use_gpu=False)
        model.fit(Y, Xb, time, max_iterations=2, verbose=False)
        assert model.speed_prior_ == 0.3 and model.behavior_prior_ == 0.05
        np.testing.assert_array_equal(model.results_.speed_prior.values, 0.3)  # stored per iteration for every fit
        np.testing.assert_array_equal(model.results_.behavior_prior.values, 0.05)

    def test_invalid_and_non_temporal(self, data):
        from simpl.simpl import SIMPL

        Y, Xb, time = data
        with pytest.raises(ValueError, match="behavior_prior"):
            SIMPL(behavior_prior="auto", use_gpu=False).fit(Y, Xb, time, max_iterations=0, verbose=False)
        with pytest.raises(ValueError, match="temporal"):
            SIMPL(speed_prior="learn", use_gpu=False).fit(Y, Xb, None, max_iterations=1, verbose=False)

    def test_interrupt_in_the_prior_search_restores_the_priors(self, data, monkeypatch):
        from simpl.simpl import SIMPL

        Y, Xb, time = data
        model = SIMPL(speed_prior="learn", behavior_prior="learn", use_gpu=False)
        model.fit(Y, Xb, time, max_iterations=3, early_stopping=False, verbose=False)
        E_step, calls = model._E_step, []

        def interrupt_on_third_candidate(*args, **kwargs):
            calls.append(1)
            if len(calls) == 3:  # inside the prior search, after the priors were set to a candidate
                raise KeyboardInterrupt
            return E_step(*args, **kwargs)

        monkeypatch.setattr(model, "_E_step", interrupt_on_third_candidate)
        model.fit(Y, Xb, time, max_iterations=1, resume=True, early_stopping=False, verbose=False)
        assert model.iteration_ == 3
        assert model.speed_prior_ == pytest.approx(float(model.results_.speed_prior.sel(iteration=3)))
        assert model.behavior_prior_ == pytest.approx(float(model.results_.behavior_prior.sel(iteration=3)))
        assert model.speed_prior_effective_ == model.speed_prior_  # Kalman filter rebuilt with those priors
        np.testing.assert_allclose(np.asarray(model.X_), model.results_.X.sel(iteration=3).values)

    def test_save_load_with_early_stopping_restores_the_returned_iteration(self, data, tmp_path):
        from simpl.simpl import SIMPL

        Y, Xb, time = data
        kwargs = dict(speed_prior="learn", behavior_prior="learn", use_gpu=False)
        model = SIMPL(**kwargs).fit(Y, Xb, time, max_iterations=6, verbose=False)
        path = tmp_path / "fit.nc"
        model.save_results(str(path))
        loaded = SIMPL(**kwargs).load(path)
        assert loaded.results_.attrs["returned_iteration"] == model.results_.attrs["returned_iteration"]
        np.testing.assert_allclose(np.asarray(loaded.X_), np.asarray(model.X_), atol=1e-6)
        assert loaded.speed_prior_ == pytest.approx(model.speed_prior_)
        assert loaded.iteration_ == model.iteration_

    def test_save_load_restores_learned_priors(self, data, tmp_path):
        from simpl.simpl import SIMPL

        Y, Xb, time = data
        kwargs = dict(speed_prior="learn", behavior_prior="learn", use_gpu=False)
        model = SIMPL(**kwargs)
        model.fit(Y, Xb, time, max_iterations=3, early_stopping=False, verbose=False)
        path = tmp_path / "learned.nc"
        model.save_results(str(path))
        loaded = SIMPL(**kwargs).load(path)
        assert loaded.speed_prior_ == pytest.approx(model.speed_prior_)
        assert loaded.behavior_prior_ == pytest.approx(model.behavior_prior_)
