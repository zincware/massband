import os

import numpy as np
import pytest
import scipp as sc
from scipy.stats import truncnorm

import massband
from massband.diffusion.yeh_hummer import (
    YehHummerFit,
    weighted_line_fit,
    yeh_hummer_correction_factor,
)
from massband.utils import sanitize_structure_name

CATION, ANION = "CCCCN1C=C[N+](=C1)C", "[B-](F)(F)(F)F"
LENGTHS = np.array([32.13, 24.80, 28.39, 17.44])
D_BOUND, ETA_BOUND = (1e-9, 1e-5), (1.0, 5000.0)  # cm^2/s, mPa*s

# Per-box values of the rerun of November 2026 (cm^2/s, variance, box length in angstrom)
# and the stored node output for KinisiYehHummer(scale_uncertainty=True).
REVPBE0_353 = {
    "temperature": 353,
    CATION: [
        (8.180665583575844e-07, 1.6657541703234871e-15, 32.127445756759585),
        (8.148325213274438e-07, 3.778644245045334e-15, 24.800597434723183),
        (7.453503515239043e-07, 1.8572278363682485e-15, 28.389597107359222),
        (5.817991782422752e-07, 5.94970559296941e-15, 17.441460947668965),
    ],
    ANION: [
        (9.036069560204534e-07, 1.9837942438826013e-15, 32.127445756759585),
        (8.924369935128831e-07, 4.2893025804135746e-15, 24.800597434723183),
        (8.996918186885858e-07, 2.5405542703765567e-15, 28.389597107359222),
        (7.827540136096095e-07, 7.611226634569662e-15, 17.441460947668965),
    ],
    "stored": {
        CATION: {
            "mean": 9.694857331886548e-07,
            "std_posterior": 1.3683625308766692e-07,
            "chi2": 2.2513138516181965,
        },
        ANION: {
            "mean": 9.62636425290373e-07,
            "std_posterior": 9.64524688909667e-08,
            "chi2": 0.17480736308162761,
        },
    },
}
B97_283 = {
    "temperature": 283,
    CATION: [
        (1.2050747746553707e-08, 1.0122109167638378e-18, 31.73513838071529),
        (2.1248503002428468e-08, 3.276068625047904e-18, 24.497758006478257),
        (1.856033109838159e-08, 2.5290711584217554e-18, 28.042932500640546),
        (9.547328281295148e-09, 4.120171928176413e-18, 17.22848373713802),
    ],
    ANION: [
        (1.1975928208264677e-08, 9.398167684936114e-19, 31.73513838071529),
        (2.2541227680886782e-08, 3.4587911517840675e-18, 24.497758006478257),
        (1.9977692366143686e-08, 2.6081811028213485e-18, 28.042932500640546),
        (1.4907474034968473e-08, 1.1905180776843277e-17, 17.22848373713802),
    ],
    "stored": {
        CATION: {
            "mean": 1.6650919992128e-08,
            "std_posterior": 1.91522352347404e-09,
            "chi2": 32.01999403876549,
        },
        ANION: {
            "mean": 1.6637778378470436e-08,
            "std_posterior": 1.0711991127628103e-09,
            "chi2": 26.063331280880824,
        },
    },
}


def node_data(case: dict) -> list[dict]:
    """Per-box input of KinisiYehHummer from a stored case."""
    boxes = []
    for i in range(4):
        box = {}
        for structure in (CATION, ANION):
            mean, var, length = case[structure][i]
            box[structure] = {
                "mean": mean,
                "std": var**0.5,
                "var": var,
                "occurrences": 1,
                "unit": "cm^2/s",
                "box": (np.eye(3) * length).tolist(),
            }
        boxes.append(box)
    return boxes


def synthetic(
    d_0: dict, viscosity: float, temperature: float, error: float
) -> list[dict]:
    """Noise-free boxes on the Yeh-Hummer line with a relative error bar."""
    factor = yeh_hummer_correction_factor(temperature)
    boxes = []
    for length in LENGTHS:
        box = {}
        for structure, value in d_0.items():
            mean = value - factor / (viscosity * length)
            box[structure] = {
                "mean": mean,
                "std": error * value,
                "var": (error * value) ** 2,
                "occurrences": 1,
                "unit": "cm^2/s",
                "box": (np.eye(3) * length).tolist(),
            }
        boxes.append(box)
    return boxes


def load_samples(path, structure: str, key: str) -> np.ndarray:
    group = sc.io.load_hdf5(
        path / f"{sanitize_structure_name(structure)}_mcmc_samples.h5"
    )
    return np.asarray(group[key]["values"], dtype=float).ravel()


def test_correction_factor_matches_kinisi():
    from kinisi.yeh_hummer import YehHummer

    td = sc.DataArray(
        data=sc.array(dims=["system"], values=[1e-6, 2e-6], variances=[1e-16, 1e-16]),
        coords={"box_length": sc.Variable(dims=["system"], values=[20.0, 30.0])},
    )
    td.unit = "cm^2/s"
    td.coords["box_length"].unit = "angstrom"
    yh = YehHummer(td, temperature=sc.scalar(353.0, unit="K"))
    assert yeh_hummer_correction_factor(353.0) == pytest.approx(yh._correction_factor)


def test_weighted_line_fit_constrained_slope():
    x = 1 / LENGTHS
    y = 1.0 + 5.0 * x  # rises with 1/L, so the slope of D_0 - slope / L is negative
    s = np.array([0.1, 0.2, 0.1, 0.3])
    free = weighted_line_fit(x, y, s)
    con = weighted_line_fit(x, y, s, constrain_slope=True)
    assert free["slope"] == pytest.approx(-5.0)
    assert free["chi2"] == pytest.approx(0.0, abs=1e-18)
    assert not free["constrained"] and con["constrained"]
    assert con["slope"] == 0.0
    assert con["intercepts"][0] == pytest.approx(np.sum(y / s**2) / np.sum(1 / s**2))
    assert con["chi2"] > free["chi2"]
    assert free["ndof"] == con["ndof"] == 2


def test_weighted_line_fit_shared_slope():
    x = np.tile(1 / LENGTHS, 2)
    groups = np.repeat([0, 1], 4)
    y = np.array([1.0, 2.0])[groups] - 7.0 * x
    fit = weighted_line_fit(x, y, np.full(8, 0.1), groups)
    assert fit["intercepts"] == pytest.approx([1.0, 2.0])
    assert fit["slope"] == pytest.approx(7.0)
    assert fit["ndof"] == 5
    single = weighted_line_fit(x[:4], y[:4], np.full(4, 0.1))
    assert fit["slope_std"] == pytest.approx(single["slope_std"] / np.sqrt(2))


@pytest.mark.parametrize("prior", ["uniform_slope", "log_viscosity"])
@pytest.mark.parametrize("shared_slope", [False, True])
def test_KinisiYehHummer_recovers_synthetic(tmp_path, prior, shared_slope):
    os.chdir(tmp_path)
    truth = {CATION: 1.0e-6, ANION: 1.2e-6}
    eta = 0.010  # Pa*s
    yh = massband.KinisiYehHummer(
        data=synthetic(truth, eta, 353, error=0.01),
        temperature=353,
        D_infinite_bound=D_BOUND,
        viscosity_bound=ETA_BOUND,
        prior=prior,
        shared_slope=shared_slope,
        seed=1,
    )
    yh.run()
    slope = yeh_hummer_correction_factor(353) / eta
    for structure, value in truth.items():
        result = yh.D_infinite[structure]
        assert result["mean"] == pytest.approx(value, rel=0.01)
        assert result["std"] == pytest.approx(result["D_lsq_std"], rel=0.15)
        assert result["slope_mean"] == pytest.approx(slope, rel=0.05)
        assert result["slope_lsq"] == pytest.approx(slope, rel=1e-6)
        assert result["chi2"] == pytest.approx(0.0, abs=1e-6)
        assert result["ndof"] == (5 if shared_slope else 2)
        assert result["prior"] == prior and result["shared_slope"] is shared_slope
        assert yh.viscosity[structure]["median"] == pytest.approx(eta, rel=0.05)
        assert yh.viscosity[structure]["unit"] == "Pa*s"
        d_0 = load_samples(yh.data_path, structure, "D_0")
        assert len(d_0) == 3200
        assert d_0.mean() == pytest.approx(result["mean"])
    if shared_slope:
        # one chain: the slope samples of both structures are the same array
        np.testing.assert_array_equal(
            load_samples(yh.data_path, CATION, "slope"),
            load_samples(yh.data_path, ANION, "slope"),
        )
        single = weighted_line_fit(
            1 / LENGTHS, np.ones(4), np.full(4, 0.01 * truth[CATION])
        )
        assert yh.D_infinite[CATION]["slope_lsq_std"] < single["slope_std"]


def test_uniform_slope_posterior_is_truncated_normal():
    """With a flat prior the posterior of a line is a normal distribution cut at slope 0."""
    case = B97_283
    values, variances, lengths = (np.array(a) for a in zip(*case[ANION]))
    td = sc.DataArray(
        data=sc.array(dims=["system"], values=values, variances=variances, unit="cm^2/s"),
        coords={
            "box_length": sc.Variable(dims=["system"], values=lengths, unit="angstrom")
        },
    )
    fit = YehHummerFit(td, 283, D_BOUND, (1e-3, 5.0))
    fit.mcmc(seed=3)
    lsq = fit.least_squares()
    assert lsq["slope"] < 0  # the hard case: the least-squares slope is unphysical
    x, s = 1 / lengths, np.sqrt(variances)
    design = np.vstack([np.ones_like(x), -x]).T / s[:, None]
    cov = np.linalg.inv(design.T @ design)
    a, b = (0 - lsq["slope"]) / lsq["slope_std"], np.inf
    slope_mean = truncnorm.mean(a, b, loc=lsq["slope"], scale=lsq["slope_std"])
    slope_std = truncnorm.std(a, b, loc=lsq["slope"], scale=lsq["slope_std"])
    d_mean = lsq["intercepts"][0] + cov[0, 1] / cov[1, 1] * (slope_mean - lsq["slope"])
    d_var = (
        cov[0, 0]
        - cov[0, 1] ** 2 / cov[1, 1]
        + (cov[0, 1] / cov[1, 1]) ** 2 * slope_std**2
    )
    assert fit.slope.min() >= 0
    assert fit.slope.mean() == pytest.approx(slope_mean, rel=0.1)
    assert fit.slope.std() == pytest.approx(slope_std, rel=0.1)
    d_0 = fit.D_infinite(0).values
    assert d_0.mean() == pytest.approx(d_mean, abs=0.1 * np.sqrt(d_var))
    assert d_0.std() == pytest.approx(np.sqrt(d_var), rel=0.1)


def test_seed_makes_the_fit_reproducible(tmp_path):
    os.chdir(tmp_path)
    kwargs = {
        "data": node_data(REVPBE0_353),
        "temperature": 353,
        "D_infinite_bound": D_BOUND,
        "viscosity_bound": ETA_BOUND,
        "prior": "uniform_slope",
        "seed": 7,
    }
    first = massband.KinisiYehHummer(**kwargs)
    first.run()
    second = massband.KinisiYehHummer(**kwargs)
    second.run()
    assert first.D_infinite == second.D_infinite


def test_uncertainty_scale_is_applied_before_the_fit(tmp_path):
    os.chdir(tmp_path)
    data = synthetic({CATION: 1.0e-6, ANION: 1.2e-6}, 0.010, 353, error=0.01)
    for box, shift in zip(data, [0.5, -0.5, 0.5, -0.5]):
        for entry in box.values():
            entry["mean"] += shift * entry["std"]  # scatter about the line, chi2 > 0
    kwargs = {
        "data": data,
        "temperature": 353,
        "D_infinite_bound": D_BOUND,
        "viscosity_bound": ETA_BOUND,
        "prior": "uniform_slope",
        "seed": 7,
    }
    plain = massband.KinisiYehHummer(**kwargs)
    plain.run()
    scaled = massband.KinisiYehHummer(uncertainty_scale=2.0, **kwargs)
    scaled.run()
    for structure in (CATION, ANION):
        a, b = plain.D_infinite[structure], scaled.D_infinite[structure]
        assert a["chi2"] > 0.1
        assert b["chi2"] == pytest.approx(a["chi2"] / 4)
        assert b["D_lsq"] == pytest.approx(a["D_lsq"])
        assert b["D_lsq_std"] == pytest.approx(2 * a["D_lsq_std"])
        assert b["std"] == pytest.approx(2 * a["std"], rel=0.1)
        assert b["uncertainty_scale"] == 2.0
        assert b["std"] == b["std_posterior"]  # no factor after the fit
    group = sc.io.load_hdf5(
        scaled.data_path / f"{sanitize_structure_name(CATION)}_mcmc_samples.h5"
    )
    stored = np.asarray(group["data"].variances)
    assert stored == pytest.approx([4 * box[CATION]["var"] for box in data])


@pytest.mark.parametrize(
    "case", [REVPBE0_353, B97_283], ids=["revPBE0-353K", "B97-3c-283K"]
)
def test_KinisiYehHummer_default_reproduces_stored_values(tmp_path, case):
    """Per-ion slope, log-uniform viscosity, factor after the fit: the rerun of November 2026."""
    os.chdir(tmp_path)
    yh = massband.KinisiYehHummer(
        data=node_data(case),
        temperature=case["temperature"],
        D_infinite_bound=D_BOUND,
        viscosity_bound=ETA_BOUND,
        scale_uncertainty=True,
    )
    yh.run()
    for structure in (CATION, ANION):
        stored, result = case["stored"][structure], yh.D_infinite[structure]
        assert result["chi2"] == pytest.approx(stored["chi2"], rel=1e-9)
        assert result["ndof"] == 2
        # two chains of the same posterior: means agree within a fraction of its width
        assert result["mean"] == pytest.approx(
            stored["mean"], abs=0.15 * stored["std_posterior"]
        )
        assert result["std_posterior"] == pytest.approx(stored["std_posterior"], rel=0.1)
        scale = max(1.0, (stored["chi2"] / 2) ** 0.5)
        assert result["std"] == pytest.approx(result["std_posterior"] * scale)
        assert result["prior"] == "log_viscosity" and result["shared_slope"] is False


def test_log_viscosity_fit_matches_kinisi():
    """YehHummerFit with the log-uniform prior samples the posterior of kinisi's class."""
    from kinisi.yeh_hummer import YehHummer

    values, variances, lengths = (np.array(a) for a in zip(*REVPBE0_353[CATION]))
    td = sc.DataArray(
        data=sc.array(dims=["system"], values=values, variances=variances, unit="cm^2/s"),
        coords={
            "box_length": sc.Variable(dims=["system"], values=lengths, unit="angstrom")
        },
    )
    bounds = (
        (D_BOUND[0] * sc.Unit("cm^2/s"), D_BOUND[1] * sc.Unit("cm^2/s")),
        (ETA_BOUND[0] * sc.Unit("mPa*s"), ETA_BOUND[1] * sc.Unit("mPa*s")),
    )
    np.random.seed(0)
    reference = YehHummer(td, temperature=sc.scalar(353.0, unit="K"), bounds=bounds)
    fit = YehHummerFit(td, 353, D_BOUND, (1e-3, 5.0), prior="log_viscosity")
    parameters = [9.0e-7, 0.02]
    assert fit.log_posterior(parameters) == pytest.approx(
        reference.log_posterior(parameters)
    )
    fit.mcmc(seed=0)
    stored = REVPBE0_353["stored"][CATION]
    d_0 = fit.D_infinite(0).values
    assert d_0.mean() == pytest.approx(stored["mean"], abs=0.15 * stored["std_posterior"])
    assert d_0.std() == pytest.approx(stored["std_posterior"], rel=0.1)


def test_NernstEinstein_from_samples(tmp_path):
    os.chdir(tmp_path)
    yh = massband.KinisiYehHummer(
        data=node_data(REVPBE0_353),
        temperature=353,
        D_infinite_bound=D_BOUND,
        viscosity_bound=ETA_BOUND,
        prior="uniform_slope",
        shared_slope=True,
        seed=5,
    )
    yh.run()
    box = node_data(REVPBE0_353)[0]
    for entry in box.values():
        entry["occurrences"] = 100
    plain = massband.NernstEinsteinIonicConductivity(
        diffusion=box, d_infinite=yh.D_infinite, temperature=353, name="plain"
    )
    plain.run()
    sampled = massband.NernstEinsteinIonicConductivity(
        diffusion=box,
        d_infinite=yh.D_infinite,
        d_infinite_samples=yh.data_path,
        temperature=353,
        name="sampled",
    )
    sampled.run()
    a, b = plain.conductivity["total"], sampled.conductivity["total"]
    assert "n_samples" not in a
    assert b["n_samples"] == 3200
    assert b["mean"] == pytest.approx(a["mean"], rel=1e-6)
    assert b["std_independent"] == pytest.approx(a["std"])
    assert b["var"] == pytest.approx(b["std"] ** 2)
    samples = np.load(sampled.data_path / "sigma_samples.npy")
    assert samples.mean() == pytest.approx(b["mean"])
    # the shared slope correlates the two diffusion coefficients, which the
    # propagation with independent species misses
    cation = load_samples(yh.data_path, CATION, "D_0")
    anion = load_samples(yh.data_path, ANION, "D_0")
    correlation = np.corrcoef(cation, anion)[0, 1]
    assert correlation > 0.3
    expected = np.sqrt(
        cation.var(ddof=1) + anion.var(ddof=1) + 2 * np.cov(cation, anion)[0, 1]
    )
    independent = np.sqrt(cation.var(ddof=1) + anion.var(ddof=1))
    assert b["std"] / b["std_independent"] == pytest.approx(
        expected / independent, rel=1e-6
    )
    assert b["std"] > b["std_independent"]
