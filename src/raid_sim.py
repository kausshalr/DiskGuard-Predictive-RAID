"""RAID reliability model: reactive rebuild vs ML-predicted proactive hot-spare copy.

For every disk-failure event (Monte Carlo, N_MC samples):

  reactive  : disk dies -> array degraded while the hot spare is rebuilt from
              parity, window  W = C / rebuild_rate, reading (n-1)*C bytes.
  predictive: with probability = detection rate the ML model raised an alarm
              L days earlier (L sampled from the measured lead-time distribution).
              The suspect disk is copied straight to the hot spare at copy_rate
              while the array is still fully redundant.
                L >= copy time  -> spare already swapped in, W = 0
                L <  copy time  -> only the uncopied fraction f = 1 - L/T_copy
                                   is rebuilt from parity, W = f * T_rebuild
              Missed failures fall back to the reactive path.

Data-loss probability of one failure event, disk hazard lam = AFR / 8760 per hour:
  single parity (RAID-5): P = 1 - exp(-(n-1) lam W)  [second disk failure]
                              + P_URE(read (n-1) C f)  [unreadable sector]
  double parity (RAID-6): a 2nd failure within W, then during the remaining
                          double-degraded time (W/2 on average) a 3rd failure or URE.
MTTDL = 1 / (n * lam * E[P_loss]).
False alarms cost one unnecessary disk copy each; reported per 1000 disk-years.
"""
import numpy as np

HOURS_PER_YEAR = 8760.0


def _p_ure(bytes_read, ure_per_bit):
    return 1.0 - np.exp(-bytes_read * 8.0 * ure_per_bit)


def simulate(n_disks, tolerance, capacity_tb, afr, detection_rate, lead_days,
             far_per_year, rebuild_mbps=50, copy_mbps=120, ure_per_bit=1e-15,
             mission_years=5, n_mc=200_000, seed=0, predictive=True):
    rng = np.random.default_rng(seed)
    cap_bytes = capacity_tb * 1e12
    t_rebuild = cap_bytes / (rebuild_mbps * 1e6) / 3600.0      # hours
    t_copy = cap_bytes / (copy_mbps * 1e6) / 3600.0            # hours
    lam = afr / HOURS_PER_YEAR

    frac = np.ones(n_mc)                                       # fraction rebuilt from parity
    if predictive and detection_rate > 0 and len(lead_days) > 0:
        hit = rng.random(n_mc) < detection_rate
        L = rng.choice(np.asarray(lead_days, float), size=n_mc) * 24.0   # hours
        frac = np.where(hit, np.clip(1.0 - L / t_copy, 0.0, 1.0), 1.0)
    W = frac * t_rebuild                                        # degraded hours

    p2 = 1.0 - np.exp(-(n_disks - 1) * lam * W)
    if tolerance == 1:
        p_ure = _p_ure((n_disks - 1) * cap_bytes * frac, ure_per_bit)
        p_loss = p2 + (1.0 - p2) * p_ure
    else:  # tolerance 2
        p3 = 1.0 - np.exp(-(n_disks - 2) * lam * W / 2.0)
        p_ure = _p_ure((n_disks - 2) * cap_bytes * frac / 2.0, ure_per_bit)
        p_loss = p2 * (p3 + (1.0 - p3) * p_ure)

    mean_p = float(p_loss.mean())
    loss_rate = n_disks * lam * mean_p                          # per hour per group
    mttdl_years = (1.0 / loss_rate) / HOURS_PER_YEAR if loss_rate > 0 else np.inf
    p_loss_mission = 1.0 - np.exp(-loss_rate * mission_years * HOURS_PER_YEAR)
    return {
        "rebuild_hours": t_rebuild,
        "copy_hours": t_copy,
        "mean_degraded_hours_per_failure": float(W.mean()),
        "degraded_hours_per_1000_disk_years": 1000 * afr * float(W.mean()),
        "zero_exposure_fraction": float((W == 0).mean()),
        "p_loss_per_failure": mean_p,
        "mttdl_years": mttdl_years,
        "groups_losing_data_per_1000_over_mission": 1000 * p_loss_mission,
        "extra_copies_per_1000_disk_years":
            1000 * (far_per_year if predictive else 0.0),
    }
