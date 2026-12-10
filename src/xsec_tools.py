"""Fast upscattering cross sections for parameter scans.

Wraps DarkNews (fork) `UpscatteringProcess.diff_xsec_Q2` and integrates it on a fixed log-Q2 grid, which is
much faster than the vegas-based `total_xsec` and has no Monte Carlo noise. 

The HNL mass is changed in place on the process object (`m_ups`), so one process per (mediator, mediator mass,
regime, helicity) tuple serves a whole m_N scan.
"""
import logging
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import DarkNews as dn
from DarkNews import pdg, const
from DarkNews import phase_space as ps

for _name in list(logging.root.manager.loggerDict):
    if _name.startswith("prettyprinter") or _name.startswith("logger.DarkNews"):
        logging.getLogger(_name).setLevel(logging.ERROR)

REGIMES = ("coherent", "p-el", "n-el")
HELICITIES = ("conserving", "flipping")
QMAX = {"coherent": 2.0, "p-el": 5.0, "n-el": 5.0}  # GeV, same cuts as DarkNews total_xsec
KF = 0.25  # GeV, Fermi momentum used in the Pauli-blocking estimate
M_NUCLEON = const.m_proton

# One diagram per mediator, first half of diagram we are interested in, since the decay part
# of the full diagram will be the same regardless of whether the dark neutrino was produced
# coherently or incoherently. This way, we get rid of dependence on the coupling for the ratios.
# However, the dark photon model still needs all diagrams (see below). 
MEDIATORS = {
    # dark photon: all diagrams (Z' and SM Z, which interfere) at MicroBooNE's kinetic mixing; R depends on epsilon for a heavy Z'
    "dark photon": dict(diagram="total", mass_key="mzprime", model=dict(Umu4=1e-3, UD4=1.0, gD=1.0, epsilon=8e-4)),
    "scalar": dict(diagram="Scalar_SQR", mass_key="mhprime", model=dict(Umu4=0.0, s_mu4=1e-3, theta=1e-3, epsilon=0.0, gD=0.0)),
    "magnetic moment": dict(diagram="TMM_SQR", mass_key=None, model=dict(Umu4=0.0, mu_tr_mu4=1e-6, epsilon=0.0, gD=0.0)),
    "Z": dict(diagram="NC_SQR", mass_key=None, model=dict(Umu4=1e-3, epsilon=0.0, gD=0.0)),
}

# cache targets
_targets = {}
def target(name):
    if name not in _targets:
        _targets[name] = dn.NuclearTarget(name)
    return _targets[name]


def make_processes(mediator, m_med=None, nucleus="Ar40", hnl_type="dirac", m4=0.1):
    """Dictionary {(regime, helicity): UpscatteringProcess} for one mediator and mediator mass (GeV)."""
    spec = MEDIATORS[mediator]
    kwargs = dict(spec["model"], name=f"{mediator}", m4=m4, HNLtype=hnl_type)
    if spec["mass_key"] is not None:
        kwargs[spec["mass_key"]] = m_med
    model = dn.model.ThreePortalModel(**kwargs)
    procs = {}
    for regime in REGIMES:
        for hel in HELICITIES:
            procs[regime, hel] = dn.UpscatteringProcess(
                nu_projectile=pdg.numu, 
                nu_upscattered=pdg.neutrino4, 
                nuclear_target=target(nucleus),
                TheoryModel=model, 
                scattering_regime=regime, 
                helicity=hel
            )
    return procs, spec["diagram"]


def pauli_factor(Q2):
    """Fermi-gas Pauli-blocking estimate for scattering on a bound nucleon (1 = no blocking)."""
    q = np.sqrt(Q2 + (Q2 / 2 / M_NUCLEON) ** 2)  # three-momentum transfer to a nucleon at rest
    x = q / KF
    return np.where(x < 2, 0.75 * x * (1 - x**2 / 12), 1.0)


def q2_grid(proc, Enu, mN, n=1200):
    """Log-spaced Q2 grid over the allowed range, or None below threshold."""
    M = proc.MA
    if Enu <= mN + mN**2 / 2 / M:
        return None
    lo = float(ps.upscattering_Q2min(Enu, mN, M))
    hi = min(float(ps.upscattering_Q2max(Enu, mN, M)), QMAX[proc.scattering_regime] ** 2)
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo <= 0 or hi <= lo:
        return None
    return np.geomspace(lo * (1 + 1e-9), hi * (1 - 1e-9), n)


def dsigma_dQ2(proc, diagram, Enu, mN, Q2):
    """Differential cross section in cm^2/GeV^2 per nucleus (nucleon count included)."""
    proc.m_ups = mN
    out = np.asarray(proc.diff_xsec_Q2(Enu, Q2, diagrams=[diagram]), dtype=float)
    return np.where(np.isfinite(out) & (out > 0), out, 0.0)


def sigma(proc, diagram, Enu, mN, n=1200, weight=None):
    """Total cross section in cm^2 per nucleus. `weight(Q2)` optionally multiplies the integrand."""
    Q2 = q2_grid(proc, Enu, mN, n)
    if Q2 is None:
        return 0.0
    y = dsigma_dQ2(proc, diagram, Enu, mN, Q2)
    if weight is not None:
        y = y * weight(Q2)
    return float(np.trapezoid(y * Q2, np.log(Q2)))


T_VIS = 0.05  # GeV, proton kinetic-energy threshold for a visible recoil (T_p = Q2 / 2M)

def sigma_all(procs, diagram, Enu, mN, n=1200):
    """Helicity-summed cross sections and derived quantities for one point.

    Returns a dict with: coh, pel, nel (cm^2 per nucleus), pel_pauli, nel_pauli (with the Pauli-blocking estimate),
    pel_vis (p-el with proton kinetic energy above T_VIS), pel_vis_pauli (the same with the Pauli-blocking estimate).
    """
    out = dict(coh=0.0, pel=0.0, nel=0.0, pel_pauli=0.0, nel_pauli=0.0, pel_vis=0.0, pel_vis_pauli=0.0)
    for (regime, hel), proc in procs.items():
        Q2 = q2_grid(proc, Enu, mN, n)
        if Q2 is None:
            continue
        y = dsigma_dQ2(proc, diagram, Enu, mN, Q2) * Q2
        lnQ2 = np.log(Q2)
        integ = lambda f: float(np.trapezoid(f, lnQ2))
        if regime == "coherent":
            out["coh"] += integ(y)
        else:
            key = "pel" if regime == "p-el" else "nel"
            out[key] += integ(y)
            out[key + "_pauli"] += integ(y * pauli_factor(Q2))
            if regime == "p-el":
                out["pel_vis"] += integ(y * (Q2 / 2 / M_NUCLEON > T_VIS))
                out["pel_vis_pauli"] += integ(y * pauli_factor(Q2) * (Q2 / 2 / M_NUCLEON > T_VIS))
    return out

KEYS = ("coh", "pel", "nel", "pel_pauli", "nel_pauli", "pel_vis")   # stored by default; older caches hold exactly these
GRID_KEYS = ("mN", "E", "m_med")

def scan_column(args):
    """Worker: all cross sections on an (m_N, E) grid for one mediator mass. Returns {key: array[m_N, E]}."""
    mediator, m_med, nucleus, hnl_type, mN_grid, E_grid, keys = args
    procs, diagram = make_processes(mediator, m_med, nucleus=nucleus, hnl_type=hnl_type)
    out = {k: np.zeros((len(mN_grid), len(E_grid))) for k in keys}
    for i, mN in enumerate(mN_grid):
        for j, E in enumerate(E_grid):
            res = sigma_all(procs, diagram, float(E), float(mN))
            for k in keys:
                out[k][i, j] = res[k]
    return out


def cached_scan(name, mediator, mN_grid, E_grid, m_med_grid=None, nucleus="Ar40", hnl_type="dirac", workers=8, cache_dir="data/scans", keys=KEYS):
    """Cross sections on a (m_med, m_N, E) grid, or (m_N, E) if the mediator has no mass to scan. Cached as .npz.

    Returns a dict with the grids and, for each key in `keys` (any outputs of `sigma_all`), an array of cm^2 per nucleus.
    """
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, name + ".npz")
    if os.path.exists(path):
        return dict(np.load(path))
    masses = [None] if m_med_grid is None else list(m_med_grid)
    jobs = [(mediator, m, nucleus, hnl_type, np.asarray(mN_grid), np.asarray(E_grid), tuple(keys)) for m in masses]
    if len(jobs) == 1 or workers <= 1:
        cols = [scan_column(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            cols = list(pool.map(scan_column, jobs))
    out = {k: (cols[0][k] if m_med_grid is None else np.stack([c[k] for c in cols])) for k in keys}
    out.update(mN=np.asarray(mN_grid), E=np.asarray(E_grid))
    if m_med_grid is not None:
        out["m_med"] = np.asarray(m_med_grid)
    np.savez_compressed(path, **out)
    return out


def flux_average(scan, flux):
    """Flux-weighted cross sections: integrates each key over the E axis (last axis) with weight flux(E)."""
    E = scan["E"]
    w = np.asarray(flux(E), dtype=float)
    norm = np.trapezoid(w, E)
    return {k: np.trapezoid(scan[k] * w, E, axis=-1) / norm for k in scan if k not in GRID_KEYS}
