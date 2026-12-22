"""Tests for simpl.utils."""

import jax.numpy as jnp
import jax.random as random
import numpy as np
import pytest
import xarray as xr

from simpl.utils import (
    _AVAILABLE_DEMO_DATA,
    _bin_indices_minuspi_pi,
    _circular_conv_fft_1d,
    _circular_mean_and_variance,
    _estimate_kernel_bandwidth,
    _wrap_minuspi_pi,
    accumulate_spikes,
    analyse_place_fields,
    calculate_mutual_information,
    calculate_spatial_information,
    cca,
    coarsen_dt,
    coefficient_of_determination,
    correlation_at_lag,
    create_speckled_mask,
    find_time_jumps,
    fit_gaussian,
    gaussian_norm_const,
    gaussian_pdf,
    gaussian_sample,
    load_demo_data,
    load_results,
    log_gaussian_pdf,
    save_results_to_netcdf,
)


class TestEstimateKernelBandwidth:
    def test_uses_multivariate_scott_rule(self):
        X = np.column_stack([np.linspace(0, 1, 100), np.linspace(-2, 2, 100)])
        scales = np.std(X, axis=0, ddof=1)
        scott_factor = (4 / (2 + 2)) ** (1 / (2 + 4)) * len(X) ** (-1 / (2 + 4))
        expected = scott_factor * np.sqrt(np.prod(scales))

        assert _estimate_kernel_bandwidth(X) == pytest.approx(expected)

    def test_zero_variance_returns_zero(self):
        assert _estimate_kernel_bandwidth(np.ones((10, 2))) == 0.0


@pytest.mark.cpu_only
class TestGaussianPdf:
    def test_correct_shape(self):
        x = jnp.array([0.0, 0.0])
        mu = jnp.array([0.0, 0.0])
        sigma = jnp.eye(2)
        result = gaussian_pdf(x, mu, sigma)
        assert result.shape == ()

    def test_known_value_1d(self):
        x = jnp.array([0.0])
        mu = jnp.array([0.0])
        sigma = jnp.array([[1.0]])
        result = gaussian_pdf(x, mu, sigma)
        expected = 1.0 / jnp.sqrt(2 * jnp.pi)
        assert jnp.allclose(result, expected, atol=1e-5)

    def test_peak_at_mean(self):
        mu = jnp.array([1.0, 2.0])
        sigma = 0.5 * jnp.eye(2)
        at_mean = gaussian_pdf(mu, mu, sigma)
        off_mean = gaussian_pdf(mu + 1.0, mu, sigma)
        assert at_mean > off_mean


@pytest.mark.cpu_only
class TestLogGaussianPdf:
    def test_consistent_with_pdf(self):
        x = jnp.array([0.5, -0.3])
        mu = jnp.array([0.0, 0.0])
        sigma = jnp.eye(2) * 2.0
        log_val = log_gaussian_pdf(x, mu, sigma)
        val = gaussian_pdf(x, mu, sigma)
        assert jnp.allclose(log_val, jnp.log(val), atol=1e-5)


class TestGaussianNormConst:
    def test_1d(self):
        sigma = jnp.array([[1.0]])
        result = gaussian_norm_const(sigma)
        expected = 1.0 / jnp.sqrt(2 * jnp.pi)
        assert jnp.allclose(result, expected, atol=1e-5)

    def test_2d(self):
        sigma = jnp.eye(2)
        result = gaussian_norm_const(sigma)
        expected = 1.0 / (2 * jnp.pi)
        assert jnp.allclose(result, expected, atol=1e-5)


class TestFitGaussian:
    def test_fit_to_known_distribution(self):
        # Create a known Gaussian-like likelihood on a grid
        x = jnp.linspace(-3, 3, 100)[:, None]
        true_mu = jnp.array([1.0])
        likelihood = jnp.exp(-0.5 * ((x - true_mu) ** 2).sum(axis=1))
        mu, mode, cov = fit_gaussian(x, likelihood[None, :])
        assert jnp.allclose(mu[0], true_mu, atol=0.1)
        assert jnp.allclose(mode[0], true_mu, atol=0.1)

    def test_returns_correct_shapes(self):
        x = jnp.ones((50, 2))
        x = x.at[:, 0].set(jnp.linspace(-1, 1, 50))
        x = x.at[:, 1].set(jnp.linspace(-1, 1, 50))
        likelihood = jnp.ones(50)
        mu, mode, cov = fit_gaussian(x, likelihood[None, :])
        assert mu.shape == (1, 2)
        assert mode.shape == (1, 2)
        assert cov.shape == (1, 2, 2)

    def test_batched(self):
        x = jnp.linspace(-3, 3, 50)[:, None]
        # Stack two likelihood vectors: peaked at 0 and 1
        L = jnp.stack(
            [
                jnp.exp(-0.5 * (x[:, 0] - 0.0) ** 2),
                jnp.exp(-0.5 * (x[:, 0] - 1.0) ** 2),
            ]
        )
        mus, modes, covs = fit_gaussian(x, L)
        assert mus.shape == (2, 1)
        assert jnp.allclose(mus[0], jnp.array([0.0]), atol=0.1)
        assert jnp.allclose(mus[1], jnp.array([1.0]), atol=0.1)


class TestCircularMeanAndVariance:
    def test_unweighted_samples_wrap_across_boundary(self):
        angles = jnp.array([jnp.pi - 0.1, -jnp.pi + 0.1])

        mean, variance = _circular_mean_and_variance(angles)

        assert jnp.allclose(_wrap_minuspi_pi(mean - jnp.pi), 0.0, atol=1e-6)
        assert jnp.allclose(variance, 0.01, atol=1e-6)

    def test_zero_resultant_uses_first_angle_as_fallback(self):
        mean, variance = _circular_mean_and_variance(jnp.array([0.0, jnp.pi]))

        assert jnp.allclose(mean, 0.0, atol=1e-6)
        assert jnp.allclose(variance, jnp.pi**2 / 2, atol=1e-6)

    def test_broadcasts_shared_angles_over_weight_batches(self):
        angles = jnp.array([jnp.pi - 0.1, -jnp.pi + 0.1, 0.0])
        weights = jnp.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

        means, variances = _circular_mean_and_variance(angles, weights)

        assert means.shape == (2,)
        assert variances.shape == (2,)
        assert jnp.allclose(_wrap_minuspi_pi(means[0] - jnp.pi), 0.0, atol=1e-6)
        assert jnp.allclose(variances, jnp.array([0.01, 0.0]), atol=1e-6)


@pytest.mark.cpu_only
class TestGaussianSample:
    def test_correct_shape(self):
        key = random.PRNGKey(0)
        mu = jnp.array([0.0, 0.0])
        sigma = jnp.eye(2)
        sample = gaussian_sample(key, mu, sigma)
        assert sample.shape == (2,)

    def test_reproducibility(self):
        mu = jnp.array([1.0])
        sigma = jnp.array([[0.5]])
        s1 = gaussian_sample(random.PRNGKey(42), mu, sigma)
        s2 = gaussian_sample(random.PRNGKey(42), mu, sigma)
        assert jnp.allclose(s1, s2)


class TestCoefficientOfDetermination:
    def test_perfect_prediction(self):
        X = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        r2 = coefficient_of_determination(X, X)
        assert jnp.allclose(r2, 1.0, atol=1e-5)

    def test_mean_prediction(self):
        Y = jnp.array([[1.0], [2.0], [3.0]])
        X = jnp.full_like(Y, Y.mean())
        r2 = coefficient_of_determination(X, Y)
        assert jnp.allclose(r2, 0.0, atol=1e-5)


class TestCCA:
    def test_identity_mapping(self):
        np.random.seed(42)
        X = jnp.array(np.random.randn(100, 2))
        coef, intercept = cca(X, X)
        X_pred = X @ coef.T + intercept
        assert jnp.allclose(X, X_pred, atol=0.1)

    def test_scaled_feature_mapping(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(200, 2)) * np.array([10.0, 0.2]) + np.array([5.0, -3.0])
        true_coef = np.array([[0.7, -0.2], [0.1, 1.4]])
        true_intercept = np.array([2.0, -1.0])
        Y = X @ true_coef.T + true_intercept

        coef, intercept = cca(jnp.array(X), jnp.array(Y))
        Y_pred = X @ coef.T + intercept

        assert np.sqrt(np.mean((Y - Y_pred) ** 2)) < 1.0


class TestCorrelationAtLag:
    def test_autocorrelation_lag_zero(self):
        X = jnp.array(np.random.randn(100, 2))
        corr = correlation_at_lag(X, X, 0)
        assert jnp.allclose(corr, 1.0, atol=1e-5)


class TestCoarsenDt:
    def test_shape_halved(self):
        T, N, D = 100, 5, 2
        Y = np.random.randint(0, 3, (T, N))
        Xb = np.random.randn(T, D)
        time = np.arange(T, dtype=float) * 0.05
        Y_c, Xb_c, time_c = coarsen_dt(Y, Xb, time, dt_multiplier=2)
        assert Y_c.shape[0] == T // 2
        assert Xb_c.shape[0] == T // 2
        assert time_c.shape[0] == T // 2

    def test_spikes_are_summed(self):
        T, N = 10, 2
        Y = np.ones((T, N), dtype=int)
        Xb = np.zeros((T, 1))
        time = np.arange(T, dtype=float)
        Y_c, _, _ = coarsen_dt(Y, Xb, time, dt_multiplier=5)
        # Each coarsened bin should sum 5 spikes per neuron
        assert np.all(Y_c == 5)

    def test_with_Xt(self):
        T, N, D = 100, 5, 2
        Y = np.random.randint(0, 3, (T, N))
        Xb = np.random.randn(T, D)
        Xt = np.random.randn(T, D)
        time = np.arange(T, dtype=float) * 0.05
        Y_c, Xb_c, time_c, Xt_c = coarsen_dt(Y, Xb, time, dt_multiplier=2, Xt=Xt)
        assert Xt_c.shape[0] == T // 2


class TestCreateSpeckledMask:
    def test_shape(self):
        mask = create_speckled_mask((100, 10), sparsity=0.1, block_size=5)
        assert mask.shape == (100, 10)

    def test_dtype(self):
        mask = create_speckled_mask((100, 10))
        assert mask.dtype == jnp.bool_

    def test_sparsity(self):
        mask = create_speckled_mask((1000, 20), sparsity=0.2, block_size=10)
        false_frac = 1.0 - float(mask.sum()) / mask.size
        assert 0.05 < false_frac < 0.5  # rough check

    def test_validates_sparsity(self):
        with pytest.raises(ValueError, match="sparsity"):
            create_speckled_mask(size=(10, 3), sparsity=-0.1, block_size=2)

    def test_sparsity_zero_returns_all_true(self):
        mask = create_speckled_mask(size=(10, 3), sparsity=0.0, block_size=2)
        assert mask.all()

    def test_validates_block_size(self):
        with pytest.raises(ValueError, match="block_size"):
            create_speckled_mask(size=(10, 3), sparsity=0.1, block_size=-1)

    def test_block_size_zero_returns_all_true(self):
        mask = create_speckled_mask(size=(10, 3), sparsity=0.1, block_size=0)
        assert mask.all()


class TestLoadDemoData:
    def test_loads_successfully(self):
        data = load_demo_data()
        assert "Y" in data
        assert "Xb" in data
        assert "time" in data

    def test_rejects_unknown_file(self):
        with pytest.raises(FileNotFoundError, match="not a known release asset"):
            load_demo_data("nonexistent.npz")

    @pytest.mark.parametrize("name", _AVAILABLE_DEMO_DATA)
    def test_release_assets_exist(self, name):
        """Check that demo data files are available in some GitHub release (not necessarily latest)."""
        import json
        import urllib.request

        api_url = "https://api.github.com/repos/TomGeorge1234/SIMPL/releases"
        req = urllib.request.Request(api_url, headers={"Accept": "application/vnd.github+json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                releases = json.loads(resp.read())
        except urllib.error.URLError as exc:
            pytest.skip(f"Cannot reach GitHub API: {exc}")

        for release in releases:
            for asset in release.get("assets", []):
                if asset["name"] == name:
                    return  # found
        pytest.fail(f'"{name}" not found as an asset in any GitHub release')


class TestSaveAndLoadResults:
    def test_round_trip(self, tmp_path, demo_data):
        from simpl.simpl import SIMPL

        N = 500
        N_neurons = min(5, demo_data["Y"].shape[1])
        model = SIMPL()
        model.fit(
            Y=demo_data["Y"][:N, :N_neurons],
            Xb=demo_data["Xb"][:N],
            time=demo_data["time"][:N],
            max_iterations=1,
        )

        path = str(tmp_path / "results.nc")
        model.save_results(path)
        loaded = load_results(path)
        assert "Y" in loaded
        assert "F" in loaded


class TestSaveResultsSham:
    """Test save_results_to_netcdf with a hand-built sham Dataset."""

    def test_sham_results_save(self, tmp_path):
        T, N = 20, 3
        ds = xr.Dataset(
            {
                "Y": xr.DataArray(np.random.poisson(1, (T, N)), dims=["time", "neuron"]),
                "spike_mask": xr.DataArray(np.ones((T, N), dtype=bool), dims=["time", "neuron"]),
                "F": xr.DataArray(
                    np.random.rand(N, 10),
                    dims=["neuron", "x"],
                    attrs={"reshape": True},
                ),
            },
            attrs={"trial_boundaries": np.array([0])},
        )
        path = str(tmp_path / "sham.nc")
        save_results_to_netcdf(ds, path)
        loaded = load_results(path)
        assert "Y" in loaded
        assert "F" in loaded
        assert "spike_mask" in loaded

    def test_sham_results_save_with_trial_boundaries(self, tmp_path):
        """trial_boundaries stored as a numpy array should serialize cleanly."""
        T, N = 20, 3
        ds = xr.Dataset(
            {
                "Y": xr.DataArray(np.random.poisson(1, (T, N)), dims=["time", "neuron"]),
                "spike_mask": xr.DataArray(np.ones((T, N), dtype=bool), dims=["time", "neuron"]),
            },
            attrs={"trial_boundaries": np.array([0, 10], dtype=np.int64)},
        )
        path = str(tmp_path / "sham_boundaries.nc")
        save_results_to_netcdf(ds, path)
        loaded = load_results(path)
        assert "Y" in loaded
        np.testing.assert_array_equal(loaded.attrs["trial_boundaries"], [0, 10])

    def test_save_does_not_mutate_input_dataset(self, tmp_path):
        T, N = 20, 3
        ds = xr.Dataset(
            {
                "Y": xr.DataArray(np.random.poisson(1, (T, N)), dims=["time", "neuron"]),
                "spike_mask": xr.DataArray(np.ones((T, N), dtype=bool), dims=["time", "neuron"]),
                "F": xr.DataArray(
                    np.random.rand(N, 10),
                    dims=["neuron", "x"],
                    attrs={"reshape": True},
                ),
            },
            attrs={"trial_boundaries": np.array([0])},
        )
        path = str(tmp_path / "sham_no_mutate.nc")
        save_results_to_netcdf(ds, path)

        assert ds["spike_mask"].dtype == bool
        assert ds["F"].attrs["reshape"] is True

    def test_sham_results_save_without_spike_mask(self, tmp_path):
        T, N = 20, 3
        ds = xr.Dataset(
            {
                "Y": xr.DataArray(np.random.poisson(1, (T, N)), dims=["time", "neuron"]),
                "F": xr.DataArray(
                    np.random.rand(N, 10),
                    dims=["neuron", "x"],
                    attrs={"reshape": True},
                ),
            },
            attrs={"trial_boundaries": np.array([0])},
        )
        path = str(tmp_path / "sham_no_mask.nc")
        save_results_to_netcdf(ds, path)
        loaded = load_results(path)

        assert "Y" in loaded
        assert "spike_mask" not in loaded


class TestCalculateSpatialInformation:
    def test_uniform_rate_map_zero_info(self):
        """A uniform firing rate map should have zero spatial information."""
        N_neurons, N_bins = 3, 50
        r = jnp.ones((N_neurons, N_bins)) * 10.0  # uniform 10 Hz everywhere
        PX = jnp.ones(N_bins) / N_bins
        si = calculate_spatial_information(r, PX)
        assert si.shape == (N_neurons,)
        assert jnp.allclose(si, 0.0, atol=1e-5)

    def test_peaked_rate_map_positive_info(self):
        """A peaked firing rate map should have positive spatial information."""
        N_bins = 100
        r = jnp.zeros((1, N_bins))
        r = r.at[0, 50].set(100.0)  # single peak
        PX = jnp.ones(N_bins) / N_bins
        si = calculate_spatial_information(r, PX)
        assert float(si[0]) > 0.0

    def test_returns_bits_per_second(self):
        """Output should scale with firing rate (bits/s, not bits/spike)."""
        N_bins = 50
        PX = jnp.ones(N_bins) / N_bins
        # Peaked rate map at two different overall scales
        r_low = jnp.zeros((1, N_bins)).at[0, 25].set(10.0)
        r_high = jnp.zeros((1, N_bins)).at[0, 25].set(100.0)
        si_low = calculate_spatial_information(r_low, PX)
        si_high = calculate_spatial_information(r_high, PX)
        # Higher rate → more bits per second
        assert float(si_high[0]) > float(si_low[0])

    def test_multiple_neurons(self):
        """Each neuron gets its own independent info value."""
        N_bins = 50
        PX = jnp.ones(N_bins) / N_bins
        r = jnp.ones((2, N_bins))
        # neuron 0: uniform → 0 info; neuron 1: peaked → positive info
        r = r.at[1, 25].set(100.0)
        si = calculate_spatial_information(r, PX)
        assert float(si[0]) < float(si[1])


class TestAccumulateSpikes:
    def _make_Y(self, T=20, N_neurons=3):
        """Create a minimal spike array for testing."""
        Y = np.zeros((T, N_neurons), dtype=int)
        Y[5, 0] = 1  # single spike at t=5 for neuron 0
        Y[10, 1] = 2  # two spikes at t=10 for neuron 1
        return Y

    def test_does_not_modify_original(self):
        """accumulate_spikes should not modify the original array."""
        Y = self._make_Y()
        original_Y = Y.copy()
        _ = accumulate_spikes(Y, window=3)
        np.testing.assert_array_equal(Y, original_Y)

    def test_window_1_is_identity(self):
        """Window of 1 should return the same Y."""
        Y = self._make_Y()
        result = accumulate_spikes(Y, window=1)
        np.testing.assert_array_equal(result, Y)

    def test_rolling_sum(self):
        """With window=3, a spike at t=5 should appear in bins 5, 6, 7."""
        Y = self._make_Y()
        Y_out = accumulate_spikes(Y, window=3)
        # Neuron 0 had a spike only at t=5
        assert Y_out[5, 0] == 1
        assert Y_out[6, 0] == 1
        assert Y_out[7, 0] == 1
        assert Y_out[8, 0] == 0  # spike falls out of window

    def test_causal(self):
        """Spikes should not appear before the original spike time."""
        Y = self._make_Y()
        Y_out = accumulate_spikes(Y, window=5)
        # Neuron 0 spike at t=5 — bins before t=5 should be unaffected
        assert Y_out[4, 0] == 0

    def test_preserves_dtype(self):
        """Output Y should have the same dtype as input Y."""
        Y = self._make_Y()
        result = accumulate_spikes(Y, window=3)
        assert result.dtype == Y.dtype


@pytest.mark.cpu_only
class TestCircularHelpers:
    def test_wrap_minuspi_pi(self):
        theta = jnp.array([0.0, jnp.pi, -jnp.pi, 3 * jnp.pi, -3 * jnp.pi])
        wrapped = _wrap_minuspi_pi(theta)
        assert jnp.all(wrapped >= -jnp.pi)
        assert jnp.all(wrapped < jnp.pi)

    def test_bin_indices(self):
        theta = jnp.array([-jnp.pi, 0.0, jnp.pi - 0.01])
        idx = _bin_indices_minuspi_pi(theta, 10)
        assert idx[0] == 0
        assert idx[-1] == 9

    def test_circular_conv(self):
        x = jnp.zeros(16)
        x = x.at[8].set(1.0)  # delta
        k = jnp.zeros(16)
        k = k.at[0].set(1.0)  # identity kernel
        result = _circular_conv_fft_1d(x, k)
        assert jnp.allclose(result, x, atol=1e-5)


class TestCorrelationAtLagNegative:
    def test_negative_lag(self):
        """Negative lag should reverse the roles of X1 and X2."""
        rng = np.random.default_rng(0)
        X = rng.standard_normal((100, 2))
        corr_pos = correlation_at_lag(X[:-5], X[5:], lag=0)
        corr_neg = correlation_at_lag(X, X, lag=-5)
        assert jnp.allclose(corr_pos, corr_neg, atol=1e-5)

    def test_negative_lag_shape(self):
        X1 = jnp.ones((50, 1))
        X2 = jnp.ones((50, 1))
        result = correlation_at_lag(X1, X2, lag=-3)
        assert jnp.isfinite(result)


class TestFindTimeJumps:
    def test_uniform_time_no_jumps(self):
        time = np.linspace(0, 10, 1000)
        jumps = find_time_jumps(time)
        # only the start index since there are no gaps
        np.testing.assert_array_equal(jumps, [0])

    def test_uniform_time_no_start(self):
        time = np.linspace(0, 10, 1000)
        jumps = find_time_jumps(time, include_start=False)
        assert len(jumps) == 0

    def test_single_gap(self):
        time = np.concatenate([np.arange(0, 5, 0.01), np.arange(10, 15, 0.01)])
        jumps = find_time_jumps(time)
        # index 0 (start) and 500 (first bin after the gap)
        assert len(jumps) == 2
        assert jumps[0] == 0
        assert jumps[1] == 500

    def test_single_gap_no_start(self):
        time = np.concatenate([np.arange(0, 5, 0.01), np.arange(10, 15, 0.01)])
        jumps = find_time_jumps(time, include_start=False)
        assert len(jumps) == 1
        assert jumps[0] == 500  # first bin after the gap

    def test_custom_threshold(self):
        time = np.array([0.0, 1.0, 2.0, 5.0, 6.0])  # gap at index 2->3
        jumps = find_time_jumps(time, threshold_multiplier=1.5)
        assert 3 in jumps


class TestCreateSpeckleMaskValidation:
    def test_invalid_size_raises(self):
        with pytest.raises(ValueError, match="size must be a pair"):
            create_speckled_mask(size=(0, 10), sparsity=0.5)

    def test_block_size_too_large_raises(self):
        with pytest.raises(ValueError, match="block_size"):
            create_speckled_mask(size=(10, 5), sparsity=0.5, block_size=10)


class TestAnalysePlaceFields:
    def test_single_neuron_2d(self):
        """A single neuron with a clear 2D bump should be detected as a place field."""
        nx, ny = 20, 20
        n_bins = nx * ny
        D = 2
        dt = 0.01
        bin_size = 0.05

        # Build 2D coordinate grid
        xs = jnp.linspace(0, 1, nx)
        ys = jnp.linspace(0, 1, ny)
        gx, gy = jnp.meshgrid(xs, ys, indexing="ij")
        xF = jnp.stack([gx.ravel(), gy.ravel()], axis=-1)  # (n_bins, 2)

        # Gaussian bump centred at (0.5, 0.5), peak well above 2Hz threshold
        r2 = (xF[:, 0] - 0.5) ** 2 + (xF[:, 1] - 0.5) ** 2
        F = 10 * dt * jnp.exp(-r2 / (2 * 0.01))
        F = F.reshape(1, -1)  # (1, n_bins)

        result = analyse_place_fields(
            F=F,
            N_neurons=1,
            N_PFmax=3,
            D=D,
            xF_shape=(nx, ny),
            xF=xF,
            dt=dt,
            bin_size=bin_size,
            n_bins=n_bins,
        )
        assert result["place_field_count"][0] == 1
        # Peak should be near (0.5, 0.5)
        pos = result["place_field_position"][0, 0]
        assert jnp.allclose(pos, jnp.array([0.5, 0.5]), atol=0.15)

    def test_no_place_fields_below_threshold(self):
        """Very low firing rates should produce zero place fields."""
        nx, ny = 20, 20
        n_bins = nx * ny
        dt = 0.01
        xs = jnp.linspace(0, 1, nx)
        ys = jnp.linspace(0, 1, ny)
        gx, gy = jnp.meshgrid(xs, ys, indexing="ij")
        xF = jnp.stack([gx.ravel(), gy.ravel()], axis=-1)
        F = 0.1 * dt * jnp.ones((1, n_bins))  # way below 2Hz threshold

        result = analyse_place_fields(
            F=F,
            N_neurons=1,
            N_PFmax=3,
            D=2,
            xF_shape=(nx, ny),
            xF=xF,
            dt=dt,
            bin_size=0.05,
            n_bins=n_bins,
        )
        assert result["place_field_count"][0] == 0


class TestCalculateMutualInformation:
    def test_uniform_rate_map_zero_mi(self):
        """A uniform firing rate should give zero mutual information."""
        N_neurons, N_bins = 2, 50
        dt = 0.02
        F = jnp.ones((N_neurons, N_bins)) * 0.2  # uniform 10 Hz * dt
        PX = jnp.ones(N_bins) / N_bins
        mi = calculate_mutual_information(F, PX, dt)
        assert mi.shape == (N_neurons,)
        assert jnp.allclose(mi, 0.0, atol=1e-4)

    def test_peaked_rate_map_positive_mi(self):
        """A peaked firing rate should give positive mutual information."""
        N_bins = 50
        dt = 0.02
        F = jnp.zeros((1, N_bins))
        F = F.at[0, 25].set(2.0)  # strong peak
        PX = jnp.ones(N_bins) / N_bins
        mi = calculate_mutual_information(F, PX, dt)
        assert float(mi[0]) > 0.0

    def test_multiple_neurons_independent(self):
        """Each neuron gets its own MI value."""
        N_bins = 50
        dt = 0.02
        PX = jnp.ones(N_bins) / N_bins
        F = jnp.ones((2, N_bins)) * 0.1
        F = F.at[1, 25].set(2.0)  # neuron 1 peaked, neuron 0 uniform
        mi = calculate_mutual_information(F, PX, dt)
        assert float(mi[0]) < float(mi[1])

    def test_mi_nonnegative(self):
        """MI should always be non-negative."""
        rng = np.random.default_rng(42)
        N_bins = 30
        dt = 0.02
        F = jnp.array(rng.exponential(0.5, (5, N_bins)))
        PX = jnp.ones(N_bins) / N_bins
        mi = calculate_mutual_information(F, PX, dt)
        assert jnp.all(mi >= -1e-6)


class TestLoadDemoDataForceDownload:
    def test_force_download_skips_cache(self, tmp_path, monkeypatch):
        """force_download=True should bypass the cache and attempt download."""
        import urllib.request

        # Pre-populate cache
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        cached_file = cache_dir / "gridcells_synthetic.npz"
        cached_file.write_bytes(b"stale")

        download_attempted = False

        def fake_urlopen(req, **kwargs):
            nonlocal download_attempted
            download_attempted = True
            # Return a fake response with a valid releases JSON

            class FakeResp:
                def read(self):
                    return b"[]"

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    pass

            return FakeResp()

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        # Patch home to use tmp_path
        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)

        with pytest.raises((FileNotFoundError, Exception)):
            # Will fail because fake releases has no assets, but we just need to
            # verify it attempted the download rather than returning cached data
            load_demo_data("gridcells_synthetic.npz", force_download=True)

        assert download_attempted
