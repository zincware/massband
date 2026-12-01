from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipp as sc
import scipp.constants as const
import zntrack
from emcee import EnsembleSampler, State
from kinisi.fitting import FittingBase
from kinisi.samples import Samples
from kinisi.yeh_hummer import YehHummer as KinisiYehHummerAnalyzer

from massband.diffusion.types import DiffusionData
from massband.utils import sanitize_structure_name

XI_CUBIC = 2.837297  # Ewald constant of a cubic box
PRIORS = ("log_viscosity", "uniform_slope")


def yeh_hummer_correction_factor(
    temperature: float, diffusion_unit: str = "cm^2/s", length_unit: str = "angstrom"
) -> float:
    """Return ``k_B T xi / (6 pi)`` in ``Pa*s * diffusion_unit * length_unit``.

    The finite-size correction is ``D_PBC = D_0 - factor / (viscosity * L)``, so
    the slope against ``1 / L`` is ``factor / viscosity``.

    Parameters
    ----------
    temperature : float
        Temperature in Kelvin.
    diffusion_unit : str, default="cm^2/s"
        Unit of the diffusion coefficients.
    length_unit : str, default="angstrom"
        Unit of the box length.

    Returns
    -------
    float
        The factor, such that ``factor / viscosity`` with the viscosity in Pa*s
        is the slope in ``diffusion_unit * length_unit``.

    Examples
    --------
    >>> round(yeh_hummer_correction_factor(300.0) * 1e9, 3)
    62.346
    """
    numerator = (
        const.Boltzmann * sc.scalar(float(temperature), unit="K") * XI_CUBIC / (6 * np.pi)
    )
    target = sc.Unit("Pa*s") * sc.Unit(diffusion_unit) * sc.Unit(length_unit)
    return float(sc.to_unit(numerator, target).value)


def weighted_line_fit(
    inv_length: np.ndarray,
    values: np.ndarray,
    errors: np.ndarray,
    groups: np.ndarray | None = None,
    constrain_slope: bool = False,
) -> dict:
    """Weighted least-squares fit of ``D = D_0[group] - slope * inv_length``.

    Parameters
    ----------
    inv_length : np.ndarray
        Inverse box lengths.
    values : np.ndarray
        Diffusion coefficients.
    errors : np.ndarray
        Standard deviations of the diffusion coefficients.
    groups : np.ndarray | None
        Integer index of the intercept that each point belongs to. With more than
        one group the slope is shared. Default: one group.
    constrain_slope : bool, default=False
        If True, a negative slope is replaced by zero and the intercepts by the
        weighted means of their groups.

    Returns
    -------
    dict
        ``intercepts`` and ``slope`` with their standard errors
        (``intercepts_std``, ``slope_std``, from the unconstrained normal
        equations), ``chi2``, ``ndof`` and ``constrained`` (True if the bound on
        the slope is active).

    Examples
    --------
    >>> x = np.array([0.02, 0.03, 0.05])
    >>> fit = weighted_line_fit(x, 2.0 - 10.0 * x, np.full(3, 0.1))
    >>> round(float(fit["intercepts"][0]), 6), round(float(fit["slope"]), 6)
    (2.0, 10.0)
    """
    x, y, s = (np.asarray(a, dtype=float) for a in (inv_length, values, errors))
    groups = np.zeros(len(x), dtype=int) if groups is None else np.asarray(groups, int)
    n_groups = int(groups.max()) + 1
    design = np.zeros((len(x), n_groups + 1))
    design[np.arange(len(x)), groups] = 1.0
    design[:, -1] = -x
    weighted = design / s[:, None]
    coef, *_ = np.linalg.lstsq(weighted, y / s, rcond=None)
    cov = np.linalg.pinv(weighted.T @ weighted)
    std = np.sqrt(np.diag(cov))
    intercepts, slope, constrained = coef[:-1], float(coef[-1]), False
    if constrain_slope and slope < 0:
        constrained, slope = True, 0.0
        w = 1.0 / s**2
        intercepts = np.array(
            [(w * y)[groups == g].sum() / w[groups == g].sum() for g in range(n_groups)]
        )
    chi2 = float((((intercepts[groups] - slope * x - y) / s) ** 2).sum())
    return {
        "intercepts": np.asarray(intercepts, float),
        "intercepts_std": std[:-1],
        "slope": slope,
        "slope_std": float(std[-1]),
        "chi2": chi2,
        "ndof": int(len(x) - n_groups - 1),
        "constrained": constrained,
    }


class YehHummerFit(FittingBase):
    """Bayesian Yeh-Hummer fit with a choice of prior and an optional shared slope.

    The model is ``D_PBC = D_0[group] - slope / L``. kinisi's own ``YehHummer``
    fits one species with a prior that is log-uniform in the viscosity. This
    class uses the same likelihood and the same sampler (``kinisi.fitting``) and
    adds two things: a prior that is uniform in the slope, and several species
    that share the slope while each keeps its own ``D_0``.

    Parameters
    ----------
    diffusion : sc.DataArray
        Diffusion coefficients with variances and a ``box_length`` coordinate,
        all species concatenated along one dimension.
    temperature : float
        Temperature in Kelvin.
    D_infinite_bound : tuple[float, float]
        Bounds of the uniform prior of every ``D_0``, in the unit of the data.
    viscosity_bound : tuple[float, float]
        Bounds of the viscosity in Pa*s. For ``prior="log_viscosity"`` the prior
        is log-uniform between them. For ``prior="uniform_slope"`` the slope is
        uniform between zero and ``correction_factor / viscosity_bound[0]``;
        the upper viscosity bound is not used, so that an infinite viscosity
        (no finite-size effect) is allowed.
    groups : np.ndarray | None
        Index of the species of each data point. Default: one species.
    prior : str, default="uniform_slope"
        ``"uniform_slope"`` or ``"log_viscosity"``.

    Attributes
    ----------
    correction_factor : float
        ``k_B T xi / (6 pi)`` in ``Pa*s * unit(D) * unit(L)``.
    """

    def __init__(
        self,
        diffusion: sc.DataArray,
        temperature: float,
        D_infinite_bound: tuple[float, float],
        viscosity_bound: tuple[float, float],
        groups: np.ndarray | None = None,
        prior: str = "uniform_slope",
    ):
        if prior not in PRIORS:
            raise ValueError(f"prior must be one of {PRIORS}, got {prior!r}")
        self.prior = prior
        self.box_lengths = diffusion.coords["box_length"]
        self.groups = (
            np.zeros(diffusion.sizes[diffusion.dims[0]], dtype=int)
            if groups is None
            else np.asarray(groups, dtype=int)
        )
        self.n_groups = int(self.groups.max()) + 1
        self.correction_factor = yeh_hummer_correction_factor(
            temperature, str(diffusion.unit), str(self.box_lengths.unit)
        )
        d_unit = diffusion.unit
        d_bounds = (D_infinite_bound[0] * d_unit, D_infinite_bound[1] * d_unit)
        names = tuple(f"D_0_{g}" for g in range(self.n_groups))
        if prior == "uniform_slope":
            slope_unit = d_unit * self.box_lengths.unit
            last_name, last_unit, last_scale = "slope", slope_unit, "linear"
            last_bounds = (
                0.0 * slope_unit,
                self.correction_factor / viscosity_bound[0] * slope_unit,
            )
        else:
            last_name, last_unit, last_scale = "viscosity", sc.Unit("Pa*s"), "log"
            last_bounds = (viscosity_bound[0] * last_unit, viscosity_bound[1] * last_unit)
        super().__init__(
            data=diffusion,
            function=self._model,
            parameter_names=(*names, last_name),
            parameter_units=(*([d_unit] * self.n_groups), last_unit),
            bounds=(*([d_bounds] * self.n_groups), last_bounds),
            coordinate_name="box_length",
            parameter_scales=(*(["linear"] * self.n_groups), last_scale),
        )

    def _slope(self, last):
        return last if self.prior == "uniform_slope" else self.correction_factor / last

    def _model(self, box_lengths, *parameters):
        d_0 = np.asarray(parameters[:-1], dtype=float)
        return d_0[self.groups] - self._slope(parameters[-1]) / np.asarray(box_lengths)

    def least_squares(self, constrain_slope: bool = False) -> dict:
        """Weighted least-squares line through the data, see `weighted_line_fit`."""
        return weighted_line_fit(
            1.0 / self.box_lengths.values,
            self.data.values,
            np.sqrt(self.data.variances),
            self.groups,
            constrain_slope,
        )

    def max_likelihood(self) -> None:
        """Start from the weighted least-squares line, moved inside the bounds."""
        fit = self.least_squares(constrain_slope=True)
        lo = np.array([b[0].value for b in self.bounds])
        hi = np.array([b[1].value for b in self.bounds])
        slope = max(fit["slope"], 1e-3 * fit["slope_std"])
        last = slope if self.prior == "uniform_slope" else self.correction_factor / slope
        start = np.clip([*fit["intercepts"], last], lo, hi)
        for name, value, unit in zip(self.parameter_names, start, self.parameter_units):
            self.data_group[name] = value * unit

    def mcmc(
        self,
        n_samples: int = 1000,
        n_walkers: int = 32,
        n_burn: int = 500,
        n_thin: int = 10,
        seed: int | None = None,
    ) -> None:
        """Sample the posterior with emcee, as ``kinisi.fitting.FittingBase.mcmc``.

        Two differences to the kinisi method: the random numbers can be seeded,
        and the walkers start inside the bounds, which matters when the
        least-squares slope lies at zero.

        Parameters
        ----------
        n_samples : int, default=1000
            Steps per walker that are kept.
        n_walkers : int, default=32
            Number of walkers.
        n_burn : int, default=500
            Steps per walker that are discarded.
        n_thin : int, default=10
            Thinning of the kept steps.
        seed : int | None
            Seed of the starting positions and of the sampler.
        """
        rng = np.random.RandomState(seed)
        values = np.array([self.data_group[p].value for p in self.parameter_names])
        lo = np.array([b[0].value for b in self.bounds], dtype=float)
        hi = np.array([b[1].value for b in self.bounds], dtype=float)
        log = np.array([s == "log" for s in self.parameter_scales])
        values[log], lo[log], hi[log] = (
            np.log(values[log]),
            np.log(lo[log]),
            np.log(hi[log]),
        )
        scales = np.abs(values) * 1e-2
        scales[scales == 0] = ((hi - lo) * 1e-3)[scales == 0]
        pos = values + scales * rng.randn(n_walkers, len(values))
        # reflect at the bounds, then keep a margin so that no walker starts on one
        pos = np.where(pos < lo, 2 * lo - pos, pos)
        pos = np.where(pos > hi, 2 * hi - pos, pos)
        pos = np.clip(pos, lo + 1e-12 * (hi - lo), hi - 1e-12 * (hi - lo))
        sampler = EnsembleSampler(n_walkers, len(values), self._sampling_log_prob)
        sampler.run_mcmc(
            State(pos, random_state=rng.get_state()), n_samples + n_burn, progress=False
        )
        chain = sampler.get_chain(discard=n_burn, thin=n_thin, flat=True)
        chain[:, log] = np.exp(chain[:, log])
        for i, name in enumerate(self.parameter_names):
            self.data_group[name] = Samples(chain[:, i], unit=self.parameter_units[i])

    def D_infinite(self, group: int = 0) -> Samples:
        """Samples of the infinite-size diffusion coefficient of one species."""
        return self.data_group[f"D_0_{group}"]

    @property
    def slope(self) -> np.ndarray:
        """Samples of the slope against ``1 / L`` in ``unit(D) * unit(L)``."""
        return self._slope(self.data_group[self.parameter_names[-1]].values)

    @property
    def shear_viscosity(self) -> np.ndarray:
        """Samples of the viscosity in Pa*s, ``correction_factor / slope``."""
        return self.correction_factor / self.slope


def _statistics(samples: np.ndarray) -> dict:
    p16, median, p84 = np.percentile(samples, [16, 50, 84])
    return {"median": float(median), "p16": float(p16), "p84": float(p84)}


class KinisiYehHummer(zntrack.Node):
    """Perform Yeh-Hummer finite-size correction for diffusion coefficients.

    Analyzes diffusion coefficients from simulations at different box sizes to
    extrapolate the infinite-size diffusion coefficient and estimate viscosity.

    Parameters
    ----------
    data : list[dict[str, DiffusionData]]
        List where each entry corresponds to a box size. Each dict maps structure
        names to their DiffusionData at that box size.
    temperature : float
        Simulation temperature in Kelvin.
    D_infinite_bound : tuple[float, float], optional
        Lower and upper bounds for infinite-size diffusion coefficient prior in cm^2/s.
    viscosity_bound : tuple[float, float], optional
        Lower and upper bounds for viscosity prior in mPa*s.
    scale_uncertainty : bool, default=False
        The fit assumes that the boxes differ only through the finite-size
        correction and their uncertainties. ``chi2`` of the weighted least-squares
        line through the boxes tests this. If True and ``chi2 / ndof`` exceeds one,
        the standard deviation of ``D_infinite`` is multiplied by
        ``sqrt(chi2 / ndof)``, so that the nodes that use it see an uncertainty
        that covers the scatter of the boxes. The posterior value is kept in
        ``std_posterior``. The stored samples are not changed by this factor;
        use ``uncertainty_scale`` when the samples are used downstream.
    shared_slope : bool, default=False
        If False, every structure gets its own slope (its own viscosity). If
        True, all structures are fitted together with one slope and one
        ``D_infinite`` each. The finite-size correction contains only the
        viscosity of the liquid, so in theory the slope is the same for all
        species.
    prior : str, default="log_viscosity"
        ``"log_viscosity"``: log-uniform in the viscosity between
        ``viscosity_bound``. This prior favours a large viscosity, that is a
        small correction, and pulls ``D_infinite`` down when the slope is poorly
        determined. ``"uniform_slope"``: uniform in the slope against ``1 / L``
        (uniform in ``1 / viscosity``) between zero and the slope of the lower
        viscosity bound; the upper viscosity bound is not used.
    uncertainty_scale : float, default=1.0
        Factor applied to the standard deviation of every box before the fit,
        for example a scale factor pooled over several fits. It propagates into
        the posterior and its samples.
    seed : int | None, default=None
        Seed of the sampler. Separate fits use ``seed``, ``seed + 1``, ... in the
        sorted order of the structures. Not used for the combination
        ``shared_slope=False``, ``prior="log_viscosity"``, which is fitted with
        ``kinisi.yeh_hummer``.

    Attributes
    ----------
    figures_path : Path
        Output directory for Yeh-Hummer plots.
    data_path : Path
        Output directory for MCMC sample data. One file per structure with the
        data as fitted and the samples of ``D_0``, ``viscosity`` and ``slope``.
        With ``shared_slope=True`` the samples of all structures come from one
        chain and belong together row by row.
    D_infinite : dict[str, DiffusionData]
        Infinite-size diffusion coefficient for each structure, with the
        diagnostics of the weighted least-squares line (``chi2``, ``ndof``,
        ``chi2_constrained`` for a slope of at least zero, ``slope_lsq``,
        ``D_lsq`` and their standard errors) and the posterior of the slope.
    viscosity : dict[str, DiffusionData]
        Viscosity for each structure. For ``prior="log_viscosity"`` ``mean`` and
        ``std`` are those of the posterior samples. For ``prior="uniform_slope"``
        the viscosity has no finite posterior mean; ``mean`` is the viscosity of
        the mean slope and ``std`` its first-order uncertainty. ``median``,
        ``p16`` and ``p84`` are always percentiles of the samples.

    References
    ----------
    .. [1] Yeh, I.-C., & Hummer, G. (2004). J. Phys. Chem. B, 108(15), 4572-4574.
    .. [2] https://kinisi.readthedocs.io/
    """

    data: list[dict[str, DiffusionData]] = zntrack.deps()
    temperature: float = zntrack.params()
    D_infinite_bound: tuple[float, float] | None = zntrack.params(None)
    viscosity_bound: tuple[float, float] | None = zntrack.params(None)
    scale_uncertainty: bool = zntrack.params(False)
    shared_slope: bool = zntrack.params(False)
    prior: str = zntrack.params("log_viscosity")
    uncertainty_scale: float = zntrack.params(1.0)
    seed: int | None = zntrack.params(None)

    figures_path: Path = zntrack.outs_path(zntrack.nwd / "figures")
    data_path: Path = zntrack.outs_path(zntrack.nwd / "data")

    D_infinite: dict[str, DiffusionData] = zntrack.metrics()
    viscosity: dict[str, DiffusionData] = zntrack.metrics()

    def _collect(self, structure: str) -> dict | None:
        """Values, uncertainties and box lengths of one structure over the boxes."""
        values, errors, lengths, unit = [], [], [], None
        for box_data in self.data:
            if structure not in box_data:
                continue
            diff_data = box_data[structure]
            values.append(diff_data["mean"])
            errors.append(np.sqrt(diff_data["var"]) * self.uncertainty_scale)
            lengths.append(np.mean(np.diag(np.array(diff_data["box"]))))
            unit = diff_data["unit"]
        if len(values) < 2:
            return None
        return {
            "values": np.array(values),
            "errors": np.array(errors),
            "lengths": np.array(lengths),
            "unit": unit,
        }

    @staticmethod
    def _data_array(values, errors, lengths, unit) -> sc.DataArray:
        return sc.DataArray(
            data=sc.array(dims=["system"], values=values, variances=errors**2, unit=unit),
            coords={
                "box_length": sc.Variable(
                    dims=["system"], values=lengths, unit="angstrom"
                )
            },
        )

    def run(self):
        """Execute Yeh-Hummer analysis for all structures."""
        if self.prior not in PRIORS:
            raise ValueError(f"prior must be one of {PRIORS}, got {self.prior!r}")
        self.figures_path.mkdir(parents=True, exist_ok=True)
        self.data_path.mkdir(parents=True, exist_ok=True)

        self.D_infinite = {}
        self.viscosity = {}

        # Find all unique structures across all box sizes
        all_structures = set()
        for box_data in self.data:
            all_structures.update(box_data.keys())
        collected = {s: self._collect(s) for s in sorted(all_structures)}
        collected = {s: c for s, c in collected.items() if c is not None}

        if self.shared_slope:
            self._run_shared(collected)
        else:
            for index, (structure, points) in enumerate(collected.items()):
                self._run_single(structure, points, index)

    def _bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Bounds in cm^2/s and Pa*s; the defaults of kinisi if none are given."""
        if self.D_infinite_bound is None or self.viscosity_bound is None:
            raise ValueError(
                "D_infinite_bound and viscosity_bound are required for "
                "shared_slope=True or prior='uniform_slope'"
            )
        eta = (self.viscosity_bound[0] * 1e-3, self.viscosity_bound[1] * 1e-3)
        return tuple(self.D_infinite_bound), eta

    def _run_single(self, structure: str, points: dict, index: int) -> None:
        td = self._data_array(**points)
        if self.prior == "log_viscosity":
            # kinisi's own class, unchanged behaviour
            bounds = None
            if self.D_infinite_bound is not None and self.viscosity_bound is not None:
                bounds = (
                    (
                        self.D_infinite_bound[0] * sc.Unit("cm^2/s"),
                        self.D_infinite_bound[1] * sc.Unit("cm^2/s"),
                    ),
                    (
                        self.viscosity_bound[0] * sc.Unit("mPa*s"),
                        self.viscosity_bound[1] * sc.Unit("mPa*s"),
                    ),
                )
            yh = KinisiYehHummerAnalyzer(
                td, temperature=sc.scalar(value=self.temperature, unit="K"), bounds=bounds
            )
            yh.mcmc()
            d_0 = np.asarray(yh.D_infinite.values, dtype=float)
            factor = float(yh._correction_factor)
            slope = factor / np.asarray(yh.shear_viscosity.values, dtype=float)
        else:
            d_bound, eta_bound = self._bounds()
            d_bound = tuple(
                sc.to_unit(sc.scalar(b, unit="cm^2/s"), td.unit).value for b in d_bound
            )
            fit = YehHummerFit(td, self.temperature, d_bound, eta_bound, prior=self.prior)
            # one random stream per structure: with a common stream the chains of
            # separate fits would be correlated
            fit.mcmc(seed=None if self.seed is None else self.seed + index)
            d_0, slope, factor = (
                fit.D_infinite(0).values,
                fit.slope,
                fit.correction_factor,
            )
        lsq = weighted_line_fit(1 / points["lengths"], points["values"], points["errors"])
        con = weighted_line_fit(
            1 / points["lengths"],
            points["values"],
            points["errors"],
            constrain_slope=True,
        )
        self._store(structure, points, d_0, slope, factor, lsq, con, 0, "structure")
        self._plot_yeh_hummer(structure, points, d_0, slope)

    def _run_shared(self, collected: dict[str, dict]) -> None:
        structures = list(collected)
        units = {collected[s]["unit"] for s in structures}
        if len(units) != 1:
            raise ValueError(f"all structures need the same unit, got {units}")
        values = np.concatenate([collected[s]["values"] for s in structures])
        errors = np.concatenate([collected[s]["errors"] for s in structures])
        lengths = np.concatenate([collected[s]["lengths"] for s in structures])
        groups = np.concatenate(
            [np.full(len(collected[s]["values"]), i) for i, s in enumerate(structures)]
        )
        td = self._data_array(values, errors, lengths, units.pop())
        d_bound, eta_bound = self._bounds()
        d_bound = tuple(
            sc.to_unit(sc.scalar(b, unit="cm^2/s"), td.unit).value for b in d_bound
        )
        fit = YehHummerFit(
            td, self.temperature, d_bound, eta_bound, groups=groups, prior=self.prior
        )
        fit.mcmc(seed=self.seed)
        lsq, con = fit.least_squares(), fit.least_squares(constrain_slope=True)
        for i, structure in enumerate(structures):
            d_0 = fit.D_infinite(i).values
            self._store(
                structure,
                collected[structure],
                d_0,
                fit.slope,
                fit.correction_factor,
                lsq,
                con,
                i,
                "all structures",
            )
            self._plot_yeh_hummer(structure, collected[structure], d_0, fit.slope)

    def _store(
        self,
        structure: str,
        points: dict,
        d_0: np.ndarray,
        slope: np.ndarray,
        factor: float,
        lsq: dict,
        con: dict,
        group: int,
        scope: str,
    ) -> None:
        """Write the samples of one structure and fill the metrics."""
        unit = points["unit"]
        slope_unit = f"{unit}*angstrom"
        with np.errstate(divide="ignore"):
            viscosity = factor / slope
        # The model is D_PBC = D_0 - correction_factor / (viscosity * box_length)
        # = D_0 - slope / box_length, with the units of the data, Pa*s and angstrom.
        sc.DataGroup(
            {
                "data": self._data_array(**points),
                "D_0": Samples(d_0, unit=sc.Unit(unit))._to_datagroup(),
                "viscosity": Samples(viscosity, unit=sc.Unit("Pa*s"))._to_datagroup(),
                "slope": Samples(slope, unit=sc.Unit(slope_unit))._to_datagroup(),
                "correction_factor": sc.scalar(float(factor)),
                "uncertainty_scale": sc.scalar(float(self.uncertainty_scale)),
            }
        ).save_hdf5(
            self.data_path / f"{sanitize_structure_name(structure)}_mcmc_samples.h5"
        )

        # Scatter of the boxes about the weighted least-squares line
        ndof, chi2, scale = lsq["ndof"], float("nan"), 1.0
        if ndof > 0:
            chi2 = lsq["chi2"]
            if self.scale_uncertainty:
                scale = max(1.0, float(np.sqrt(chi2 / ndof)))

        n_boxes = len(points["values"])
        posterior_std = float(np.std(d_0, ddof=1))
        std = posterior_std * scale
        slope_mean, slope_std = float(np.mean(slope)), float(np.std(slope, ddof=1))
        self.D_infinite[structure] = {
            "mean": float(np.mean(d_0)),
            "std": std,
            "var": std**2,
            "occurrences": n_boxes,
            "unit": unit,
            "box": None,
            "std_posterior": posterior_std,
            "chi2": chi2,
            "ndof": ndof,
            "chi2_constrained": con["chi2"] if ndof > 0 else float("nan"),
            "chi2_scope": scope,
            "D_lsq": float(lsq["intercepts"][group]),
            "D_lsq_std": float(lsq["intercepts_std"][group]),
            "slope_lsq": lsq["slope"],
            "slope_lsq_std": lsq["slope_std"],
            "slope_mean": slope_mean,
            "slope_std": slope_std,
            "slope_unit": slope_unit,
            "prior": self.prior,
            "shared_slope": self.shared_slope,
            "uncertainty_scale": float(self.uncertainty_scale),
            **_statistics(d_0),
        }
        if self.prior == "log_viscosity":
            eta_mean, eta_std = (
                float(np.mean(viscosity)),
                float(np.std(viscosity, ddof=1)),
            )
            definition = "mean and standard deviation of the posterior samples"
        else:
            eta_mean = factor / slope_mean
            eta_std = eta_mean * slope_std / slope_mean
            definition = "viscosity of the mean slope, first-order uncertainty"
        self.viscosity[structure] = {
            "mean": eta_mean,
            "std": eta_std,
            "var": eta_std**2,
            "occurrences": n_boxes,
            "unit": "Pa*s",
            "box": None,
            "definition": definition,
            **_statistics(viscosity),
        }

    def _plot_yeh_hummer(
        self, structure: str, points: dict, d_0: np.ndarray, slope: np.ndarray
    ) -> None:
        """Create Yeh-Hummer plot with credible intervals."""
        safe_structure = sanitize_structure_name(structure)
        fig, ax = plt.subplots()

        credible_intervals = [[16, 84], [2.5, 97.5], [0.15, 99.85]]
        alpha = [0.6, 0.4, 0.2]

        inv_L_data = 1 / points["lengths"]
        inv_L_extended = np.linspace(0, np.max(inv_L_data) * 1.1, 50)

        ax.errorbar(
            inv_L_data,
            points["values"],
            points["errors"],
            marker="o",
            ls="",
            color="k",
            zorder=10,
        )

        # D_PBC = D_0 - slope / L
        predictions = d_0[np.newaxis, :] - slope[np.newaxis, :] * inv_L_extended[:, None]
        for i, ci in enumerate(credible_intervals):
            ax.fill_between(
                inv_L_extended,
                *np.percentile(predictions, ci, axis=1),
                alpha=alpha[i],
                color="#0173B2",
                lw=0,
            )

        ax.set_xlabel("1 / L / angstrom")
        ax.set_ylabel(f"D  / {points['unit']}")
        ax.set_title(f"Yeh-Hummer Analysis: {structure}")

        fig.savefig(
            self.figures_path / f"{safe_structure}.png", dpi=300, bbox_inches="tight"
        )
        plt.close(fig)
