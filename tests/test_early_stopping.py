"""Tests for max_iterations, the early-stopping rule and returning the best iteration."""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from simpl.simpl import SIMPL, _has_plateaued


class TestRule:
    def test_needs_two_iterations(self):
        assert not _has_plateaued([0.1, 0.1])

    def test_still_improving(self):
        assert not _has_plateaued([0.1, 0.3, 0.5, 0.6])

    def test_two_small_gains_stop(self):
        # gain so far 0.5; last two gains 0.001 < 1% of 0.5
        assert _has_plateaued([0.1, 0.4, 0.6, 0.601, 0.602])

    def test_one_small_gain_is_not_enough(self):
        assert not _has_plateaued([0.1, 0.4, 0.6, 0.7, 0.701])

    def test_decline_counts_as_no_gain(self):
        assert _has_plateaued([0.1, 0.5, 0.49, 0.48])

    def test_never_improving_stops(self):
        assert _has_plateaued([0.5, 0.4, 0.3])

    def test_moving_priors_keep_it_going(self):
        b = [0.1, 0.4, 0.6, 0.601, 0.602]
        assert not _has_plateaued(b, prior_changes=[np.inf, np.inf, 0.5, 0.01, 0.10])
        assert _has_plateaued(b, prior_changes=[np.inf, np.inf, 0.5, 0.01, 0.01])


@pytest.fixture(scope="module")
def data(demo_data):
    N = 3000
    return demo_data["Y"][:N, :20], demo_data["Xb"][:N], demo_data["time"][:N]


@pytest.fixture(scope="module")
def data_best_not_last(demo_data):
    """Few neurons and a loose speed prior (5.0): the best iteration comes well before the last."""
    N = 2000
    return demo_data["Y"][:N, :8], demo_data["Xb"][:N], demo_data["time"][:N]


def _bps(model):
    return model.loglikelihoods_.bits_per_spike_val


class TestFit:
    def test_without_early_stopping_runs_all_and_returns_last(self, data):
        Y, Xb, time = data
        model = SIMPL(speed_prior=0.3, use_gpu=False).fit(
            Y, Xb, time, max_iterations=4, early_stopping=False, verbose=False
        )
        assert model.iteration_ == 4
        assert model.results_.attrs["returned_iteration"] == 4
        np.testing.assert_array_equal(np.asarray(model.X_), model.results_.X.sel(iteration=4).values)

    def test_early_stopping_returns_best(self, data):
        Y, Xb, time = data
        model = SIMPL(speed_prior=0.3, use_gpu=False).fit(Y, Xb, time, max_iterations=8, verbose=False)
        b = _bps(model)
        its = b.iteration.values[b.iteration.values >= 0]
        best = int(its[np.argmax(b.sel(iteration=its).values)])
        assert model.best_iteration_ == best
        assert model.results_.attrs["returned_iteration"] == best
        np.testing.assert_allclose(np.asarray(model.X_), model.results_.X.sel(iteration=best).values)
        np.testing.assert_allclose(
            np.asarray(model.F_).reshape(model.N_neurons_, -1),
            model.results_.F.sel(iteration=best).values.reshape(model.N_neurons_, -1),
        )

    def test_early_stopping_stops_on_a_plateau(self, data):
        Y, Xb, time = data
        model = SIMPL(speed_prior=0.3, use_gpu=False).fit(Y, Xb, time, max_iterations=30, verbose=False)
        b = _bps(model)
        values = b.sel(iteration=np.arange(model.iteration_ + 1)).values
        assert model.iteration_ < 30  # this data plateaus well before the cap
        assert _has_plateaued(values)
        assert not any(_has_plateaued(values[: k + 1]) for k in range(2, model.iteration_))

    def test_resume_continues_from_last_and_keeps_best(self, data_best_not_last):
        Y, Xb, time = data_best_not_last
        model = SIMPL(speed_prior=5.0, use_gpu=False).fit(Y, Xb, time, max_iterations=6, verbose=False)
        last, returned = model.iteration_, model.results_.attrs["returned_iteration"]
        assert returned < last  # precondition: the best iteration is returned, not the last
        model.fit(Y, Xb, time, max_iterations=1, resume=True, early_stopping=False, verbose=False)
        assert model.iteration_ == last + 1
        # the resumed iteration was decoded with the last iteration's fields, not the returned one's
        F_last = jnp.asarray(model.results_.F.sel(iteration=last).values.reshape(model.N_neurons_, -1))
        expected = np.asarray(model._E_step(Y=model.Y_, F=F_last)["X"])
        np.testing.assert_allclose(model.results_.X.sel(iteration=last + 1).values, expected, atol=1e-5)
        model.fit(Y, Xb, time, max_iterations=3, resume=True, verbose=False)  # early stopping: returns the overall best
        b = _bps(model)
        its = np.arange(model.iteration_ + 1)
        assert model.best_iteration_ == int(its[np.argmax(b.sel(iteration=its).values)])

    def test_resume_with_zero_iterations_keeps_the_returned_iteration(self, data_best_not_last):
        Y, Xb, time = data_best_not_last
        model = SIMPL(speed_prior=5.0, use_gpu=False).fit(Y, Xb, time, max_iterations=6, verbose=False)
        returned = model.results_.attrs["returned_iteration"]
        assert returned < model.iteration_  # precondition
        model.fit(Y, Xb, time, max_iterations=0, resume=True, verbose=False)
        assert model.results_.attrs["returned_iteration"] == returned
        np.testing.assert_allclose(np.asarray(model.X_), model.results_.X.sel(iteration=returned).values)

    def test_interrupt_restores_the_last_completed_iteration(self, data, monkeypatch):
        Y, Xb, time = data
        model = SIMPL(speed_prior=0.3, use_gpu=False)
        model.fit(Y, Xb, time, max_iterations=3, early_stopping=False, verbose=False)

        def interrupt(*args, **kwargs):  # in the M-step, after iteration 4's E-step replaced E_
            raise KeyboardInterrupt

        monkeypatch.setattr(model, "_M_step", interrupt)
        model.fit(Y, Xb, time, max_iterations=1, resume=True, early_stopping=False, verbose=False)
        assert model.iteration_ == 3
        np.testing.assert_allclose(np.asarray(model.X_), model.results_.X.sel(iteration=3).values)
        np.testing.assert_allclose(np.asarray(model.E_["mu_s"]), model.results_.mu_s.sel(iteration=3).values)

    def test_n_iterations_is_deprecated(self, data):
        Y, Xb, time = data
        model = SIMPL(speed_prior=0.3, use_gpu=False)
        with pytest.warns(FutureWarning, match="max_iterations"):
            model.fit(Y, Xb, time, n_iterations=2, early_stopping=False, verbose=False)
        assert model.iteration_ == 2

    def test_no_warning_with_max_iterations(self, data):
        Y, Xb, time = data
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            SIMPL(speed_prior=0.3, use_gpu=False).fit(Y, Xb, time, max_iterations=1, verbose=False)

    def test_save_load_returns_the_same_iteration(self, data_best_not_last, tmp_path):
        Y, Xb, time = data_best_not_last
        model = SIMPL(speed_prior=5.0, use_gpu=False).fit(Y, Xb, time, max_iterations=6, verbose=False)
        assert model.results_.attrs["returned_iteration"] < model.iteration_  # precondition
        path = tmp_path / "fit.nc"
        model.save_results(str(path))
        loaded = SIMPL(speed_prior=5.0, use_gpu=False).load(path)
        assert loaded.results_.attrs["returned_iteration"] == model.results_.attrs["returned_iteration"]
        np.testing.assert_allclose(np.asarray(loaded.X_), np.asarray(model.X_), atol=1e-6)
        assert loaded.iteration_ == model.iteration_

    def test_load_then_resume_keeps_FX_of_the_returned_iteration(self, data_best_not_last, tmp_path):
        Y, Xb, time = data_best_not_last
        model = SIMPL(speed_prior=5.0, use_gpu=False).fit(
            Y, Xb, time, max_iterations=6, early_stopping=False, verbose=False
        )
        path = tmp_path / "fit.nc"
        model.save_results(str(path))
        loaded = SIMPL(speed_prior=5.0, use_gpu=False).load(path)
        assert loaded.best_iteration_ < loaded.iteration_  # precondition
        loaded.fit(Y, Xb, time, max_iterations=2, resume=True, verbose=False)
        r = loaded.results_
        returned = r.attrs["returned_iteration"]
        F = jnp.asarray(r.F.sel(iteration=returned).values.reshape(loaded.N_neurons_, -1))
        expected = loaded._interpolate_firing_rates(jnp.asarray(r.X.sel(iteration=returned).values), F)
        np.testing.assert_allclose(r.FX_last_iteration.values, np.asarray(expected), rtol=1e-5, atol=1e-6)
