"""Generator-level events for upscattering + e+e- decay in MicroBooNE, with the quantities needed to split them by hadronic activity.

Wraps the DarkNews fork's GenLauncher for the two benchmarks of MicroBooNE's e+e- search (arXiv:2502.10900):
- "dual" (their Fig. 4b): nu_mu A -> N5 A, N5 -> N4 e+ e-, with m4 = m5 / (1 + delta);
- "single" (their Fig. 4a): nu_mu A -> N4 A, N4 -> nu e+ e- (through an on-shell mediator if it is lighter than N4).
The `mN` argument is the mass of the upscattered neutrino in both cases (m5 for dual, m4 for single).
Each point is cached as a flat parquet file.

Everything here is truth level: free nucleons at rest, no Fermi motion, no final-state interactions, no detector.
"""

import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import xsec_tools as xt

T_TRACK = 0.050        # GeV, proton kinetic energy above which Pandora reconstructs a track (arXiv:2502.06091)
VETO_PASS_SOFT = 0.30  # fraction of events with a proton below T_TRACK that survive the proton-stub veto (same paper, ~70% rejected)

# Couplings only set the overall rate; every number taken from these samples is a ratio or a shape.
DUAL_MODELS = {
    # MicroBooNE benchmark: kinetic mixing 8e-4, |U_D4|^2 = |U_D5|^2 = 1/2, Dirac. SM Z exchange is included by the generator.
    "dark photon": lambda m: dict(mzprime=m, Umu5=1e-3, Umu4=1e-3, UD5=0.5**0.5, UD4=0.5**0.5, epsilon=8e-4, gD=1.0),
    # Scalar coupled to nucleons through mixing with the Higgs; no vector or Z contribution.
    "scalar": lambda m: dict(mhprime=m, s_mu5=1e-3, s_45=1.0, theta=1e-3, Umu5=0.0, Umu4=0.0, epsilon=0.0, gD=0.0),
}
SINGLE_MODELS = {
    # MicroBooNE Fig. 4a: kinetic mixing 8e-4; |U_D4| = 1, g_D = 1 and Dirac assumed (not stated in the paper's main text).
    "dark photon": lambda m: dict(mzprime=m, Umu4=1e-3, UD4=1.0, epsilon=8e-4, gD=1.0),
    # Same couplings as study 1: nu_mu-N4 scalar coupling, Higgs mixing to nucleons.
    "scalar": lambda m: dict(mhprime=m, s_mu4=1e-3, theta=1e-3, Umu4=0.0, epsilon=0.0, gD=0.0),
}


def _angle_deg(a, b):
    cos = np.einsum("ij,ij->i", a, b) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _flatten(df):
    """One row per event with the derived quantities; drops the four-vectors."""
    p4 = lambda name: df[name].to_numpy(dtype=float)  # columns: E, px, py, pz
    nu, target, recoil = p4("P_projectile"), p4("P_target"), p4("P_recoil")
    em, ep = p4("P_decay_ell_minus"), p4("P_decay_ell_plus")
    pair = em + ep
    T_recoil = recoil[:, 0] - target[:, 0]  # target is at rest, so this is the recoil kinetic energy
    Q2 = 2 * target[:, 0] * T_recoil
    regime = df["scattering_regime"].to_numpy()
    w = df["w_event_rate"].to_numpy(dtype=float)
    nucleon = regime != "coherent"
    return pd.DataFrame(
        {
            "regime": regime,
            "helicity": df["helicity"].to_numpy(),
            "w": w,
            "w_pauli": np.where(nucleon, w * xt.pauli_factor(Q2), w),  # Fermi-gas estimate on nucleon regimes only
            "Enu": nu[:, 0],
            "E_N": p4("P_decay_N_parent")[:, 0],
            "Q2": Q2,
            "T_recoil": T_recoil,
            "E_ee": pair[:, 0],
            "theta_ee": _angle_deg(pair[:, 1:], nu[:, 1:]),  # pair direction against the neutrino direction
            "opening": _angle_deg(em[:, 1:], ep[:, 1:]),
            "asymmetry": np.abs(em[:, 0] - ep[:, 0]) / pair[:, 0],
        }
    )


def generate(mediator, m_med, mN, delta=1.0, neval=20000, seed=7, cache_dir="data/events", model="dual", scratch=None):
    """Events for one benchmark point (cached). Returns the flat DataFrame described in `_flatten`.

    mN: mass of the upscattered neutrino (m5 for model="dual", m4 for model="single"; delta is ignored for "single").
    scratch: directory for the generator's temporary output; default: system tmp.
    """
    os.makedirs(cache_dir, exist_ok=True)
    tag = mediator.replace(" ", "")
    if model == "dual":
        name, masses, couplings = f"{tag}_m{m_med:g}_m5_{mN:g}_delta{delta:g}", dict(m5=mN, m4=mN / (1 + delta)), DUAL_MODELS
    elif model == "single":
        name, masses, couplings = f"single_{tag}_m{m_med:g}_m4_{mN:g}", dict(m4=mN), SINGLE_MODELS
    else:
        raise ValueError(f"unknown model {model!r}")
    path = os.path.join(cache_dir, name + ".parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    import DarkNews as dn

    if scratch is not None:
        os.makedirs(scratch, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="darknews_", dir=scratch)
    try:
        gen = dn.GenLauncher(
            **masses, HNLtype="dirac", nu_flavors=["nu_mu"], experiment="microboone", neval=neval,
            include_nelastic=True, loglevel="ERROR", path=tmp, seed=seed, **couplings[mediator](m_med),
        )  # fmt: skip
        flat = _flatten(gen.run())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    num = flat.select_dtypes("float64").columns.drop(["w", "w_pauli"])
    flat[num] = flat[num].astype("float32")  # keeps the cache small; weights stay in double precision
    flat.to_parquet(path)
    flat = pd.read_parquet(path)  # same dtypes whether freshly made or cached
    return flat


def _job(args):
    return generate(*args[:3], **args[3])


def generate_many(points, workers=8, **kwargs):
    """points: list of (mediator, m_med, mN). Returns {point: DataFrame}. kwargs go to `generate` (e.g. model, scratch)."""
    jobs = [(*p, kwargs) for p in points]
    if workers <= 1:
        frames = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            frames = list(pool.map(_job, jobs))
    return dict(zip(points, frames))


def category(ev):
    """Truth-level topology: 'coherent', 'neutron', 'soft proton' (below T_TRACK), 'proton track'."""
    out = np.full(len(ev), "coherent", dtype=object)
    out[(ev["regime"] == "n-el").to_numpy()] = "neutron"
    p = (ev["regime"] == "p-el").to_numpy()
    out[p & (ev["T_recoil"].to_numpy() < T_TRACK)] = "soft proton"
    out[p & (ev["T_recoil"].to_numpy() >= T_TRACK)] = "proton track"
    return out


CATEGORIES = ["coherent", "neutron", "soft proton", "proton track"]


def shares(ev, weight="w"):
    """Rate in each category divided by the total rate."""
    s = pd.Series(ev[weight].to_numpy(), index=category(ev)).groupby(level=0).sum().reindex(CATEGORIES).fillna(0.0)
    return s / s.sum()


def _rates_job(args):
    mediator, m_med, m5, neval, seed, scratch = args
    default_tmp = tempfile.tempdir
    tempfile.tempdir = scratch  # the generator output of a large sample is several hundred MB; None means the system default
    tmp = tempfile.mkdtemp(prefix="darknews_rates_")
    try:
        ev = generate(mediator, m_med, m5, neval=neval, seed=seed, cache_dir=tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        tempfile.tempdir = default_tmp
    cat = category(ev)
    row = {"mediator": mediator, "m_med": m_med, "m5": m5, "n_generated": len(ev)}
    for c in CATEGORIES:
        sel = cat == c
        row[c] = ev["w"].to_numpy()[sel].sum()
        row[c + " (pauli)"] = ev["w_pauli"].to_numpy()[sel].sum()
        row[c + " (rel. MC error)"] = np.sqrt((ev["w"].to_numpy()[sel] ** 2).sum()) / max(row[c], 1e-300)
    return row


def category_rates(points, neval=200000, seed=7, workers=8, scratch=None):
    """Event rate in each category for a list of (mediator, m_med, m5), from high-statistics samples that are not kept.

    Rates are in the generator's normalisation ("microboone": 6.8e20 POT, 170 t). Columns: one per category for free nucleons,
    "<category> (pauli)" with the Pauli estimate, and "<category> (rel. MC error)", the relative Monte Carlo error of the first.
    `scratch`: directory for the temporary generator output (several hundred MB per worker at the default neval); default: system tmp.
    """
    if scratch is not None:
        os.makedirs(scratch, exist_ok=True)
    jobs = [(*p, neval, seed, scratch) for p in points]
    if workers <= 1:
        rows = [_rates_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_rates_job, jobs))
    return pd.DataFrame(rows).set_index(["mediator", "m_med", "m5"])
