"""Turn a measured 3D pore size distribution into the pore generator's 2D radius distribution.

Our SEM images of machined surfaces cannot give pore sizes (see the README), so the ET-10
size distribution comes from X-ray CT of ETU-10 (Arregui-Mena et al., OSTI 1874664, Fig. 3),
which gives pore volume per bin of equivalent sphere diameter. The generator places circles
in a 2D section, so:
  1. pore volume per bin -> number of pores per bin (divide by the sphere volume, ~d^3);
  2. cut the spheres with random planes: a plane hits a sphere with probability proportional
     to its diameter, at a height h uniform in [0, R], leaving a circle of radius sqrt(R^2 - h^2);
  3. fit ln(r / um) ~ N(mu, sigma^2) truncated below min_radius_um, the generator's radius model.
Lengths are micrometers.

Usage: python -m pore_stats.et10_reference CURVE.csv [--min-diameter 2.5] [--min-radius 1.0]
CURVE.csv has the columns eq_diameter_um, pore_volume_um3, one row per equal-width bin.
"""

import argparse

import numpy as np
from scipy import optimize, stats


def section_radii(diameters, volumes, count=200_000, seed=0):
    """Sample `count` circle radii (um) seen where random planes cut the pores.

    diameters [B] are bin centers (um), volumes [B] the pore volume in each bin.
    """
    rng = np.random.default_rng(seed)
    weights = volumes / diameters ** 3 * diameters       # pores per bin, times the chance of a cut
    width = np.diff(diameters).mean() if len(diameters) > 1 else 0.0
    d = rng.choice(diameters, count, p=weights / weights.sum()) + rng.uniform(-width / 2, width / 2, count)
    radius = d / 2
    return np.sqrt(radius ** 2 - (rng.uniform(0, 1, count) * radius) ** 2)


def fit_truncated_lognormal(radii, min_radius, max_radius=np.inf):
    """Maximum-likelihood (mu, sigma) of ln(r) ~ N(mu, sigma^2) truncated to [min_radius, max_radius]."""
    x = np.log(radii[(radii >= min_radius) & (radii <= max_radius)])
    low, high = np.log(min_radius), np.log(max_radius)

    def negative_log_likelihood(p):
        mu, sigma = p
        if sigma <= 0:
            return np.inf
        kept = stats.norm.cdf(high, mu, sigma) - stats.norm.cdf(low, mu, sigma)
        return -(stats.norm.logpdf(x, mu, sigma) - np.log(kept)).sum()

    return optimize.minimize(negative_log_likelihood, [x.mean(), x.std()], method="Nelder-Mead").x


def sample_truncated_lognormal(mu, sigma, min_radius, max_radius, count, seed=0):
    """Radii (um) drawn the way the generator draws them."""
    low, high = (np.log(min_radius) - mu) / sigma, (np.log(max_radius) - mu) / sigma
    return np.exp(stats.truncnorm.rvs(low, high, loc=mu, scale=sigma, size=count, random_state=seed))


def main(argv=None):
    parser = argparse.ArgumentParser(description="ET-10 2D pore radius distribution from a CT size curve.")
    parser.add_argument("curve", help="CSV with eq_diameter_um, pore_volume_um3")
    parser.add_argument("--min-diameter", type=float, default=2.5,
                        help="smallest CT pore diameter to trust, um (the CT voxels are ~1 um)")
    parser.add_argument("--min-radius", type=float, default=1.0, help="the generator's min_radius_um")
    parser.add_argument("--max-radius", type=float, default=np.inf, help="the generator's max_radius_um")
    args = parser.parse_args(argv)
    diameters, volumes = np.loadtxt(args.curve, delimiter=",", skiprows=1, ndmin=2).T
    keep = diameters >= args.min_diameter
    radii = section_radii(diameters[keep], volumes[keep])
    radii = radii[radii >= args.min_radius]
    mu, sigma = fit_truncated_lognormal(radii, args.min_radius, args.max_radius)
    fitted = sample_truncated_lognormal(mu, sigma, args.min_radius, args.max_radius, len(radii))
    print(f"2D section radii >= {args.min_radius} um (CT pores >= {args.min_diameter} um diameter), "
          f"fit capped at {args.max_radius} um:")
    print(f"  radius_mu {mu:.3f}, radius_sigma {sigma:.3f}  (median {np.exp(mu):.2f} um); "
          f"{(radii > args.max_radius).mean():.2%} of data pores are above the cap")
    print("  percentiles 10/50/90/99 data:", np.round(np.percentile(radii, [10, 50, 90, 99]), 2),
          " fit:", np.round(np.percentile(fitted, [10, 50, 90, 99]), 2), "um")
    print("  mean r^2 (sets pores per mm2 at a given porosity): "
          f"data {np.mean(radii ** 2):.2f}, fit {np.mean(fitted ** 2):.2f} um2")
    print("explicit-pore cutoff -> share of pore area that would be meshed as holes (data | fit):")
    for cutoff in (2, 3, 4, 5, 6, 8, 10, 20):
        share = [(r[r >= cutoff] ** 2).sum() / (r ** 2).sum() for r in (radii, fitted)]
        print(f"  r >= {cutoff:2d} um: {(radii >= cutoff).mean():6.1%} of pores, "
              f"{share[0]:6.1%} | {share[1]:6.1%} of pore area")


if __name__ == "__main__":
    main()
