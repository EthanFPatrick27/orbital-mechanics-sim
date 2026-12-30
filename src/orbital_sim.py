from dataclasses import dataclass
import numpy as np
G = 6.67e-11
EARTH_MASS = 5.97e24
EARTH_RADIUS = 6.37e6
def mu_from_mass(mass_kg: float):
    return float(G * mass_kg)
@dataclass 
class OrbitalElements:
    mu: float
    specific_energy: float
    semi_major_axis: float | None
    eccentricity: float
    periapsis: float
    apoapsis: float | None
    period: float | None
    regime: str

def compute_elements(
    r_vec: np.ndarray,
    v_vec: np.ndarray,
    mu: float,
    *,
    ecc_tol: float = 1e-4,
    parabolic_tol: float = 1e-3,
) -> OrbitalElements:
    r = np.asarray(r_vec, dtype=float)
    v = np.asarray(v_vec, dtype=float)

    if r.shape != (2,) or v.shape != (2,):
        raise ValueError("r_vec and v_vec must be 2-element vectors.")
    if mu <= 0.0:
        raise ValueError("mu must be positive.")

    r_mag = float(np.linalg.norm(r))
    v_mag = float(np.linalg.norm(v))
    if r_mag == 0.0:
        raise ValueError("Position vector magnitude must be non-zero.")

    # Specific orbital energy: eps = v^2 / 2 - mu / r
    specific_energy = 0.5 * v_mag**2 - mu / r_mag

    # 2D specific angular momentum (z-component): h = rx * vy - ry * vx
    h_z = float(r[0] * v[1] - r[1] * v[0])

    # Eccentricity vector: e = ((v^2 - mu/r)*r - (r·v)*v) / mu
    r_dot_v = float(np.dot(r, v))
    e_vec = ((v_mag**2 - mu / r_mag) * r - r_dot_v * v) / mu
    eccentricity = float(np.linalg.norm(e_vec))

    # Semi-major axis, apsides, period, and regime
    if abs(eccentricity - 1.0) <= parabolic_tol:
        regime = "Parabolic"
        semi_major_axis = None
        apoapsis = None
        period = None
        periapsis = 0.5 * (h_z**2) / mu
    elif eccentricity < 1.0:
        semi_major_axis = -mu / (2.0 * specific_energy)
        periapsis = semi_major_axis * (1.0 - eccentricity)
        apoapsis = semi_major_axis * (1.0 + eccentricity)
        period = 2.0 * np.pi * np.sqrt((semi_major_axis**3) / mu)
        regime = "Circular" if eccentricity <= ecc_tol else "Elliptical"
    else:
        regime = "Hyperbolic"
        semi_major_axis = -mu / (2.0 * specific_energy)
        periapsis = (h_z**2) / (mu * (1.0 + eccentricity))
        apoapsis = None
        period = None

    return OrbitalElements(
        mu=mu,
        specific_energy=specific_energy,
        eccentricity=eccentricity,
        semi_major_axis=semi_major_axis,
        periapsis=periapsis,
        apoapsis=apoapsis,
        period=period,
        regime=regime,
    )

def two_body_acceleration(r_vec: np.ndarray, mu: float) -> np.ndarray:
    r = np.asarray(r_vec, dtype=float)
    r_mag = float(np.linalg.norm(r))
    if r_mag == 0.0:
        raise ValueError("Position vector magnitude must be non-zero.")
    return -mu * r / (r_mag ** 3)


def rk4_step(state: np.ndarray, dt: float, mu: float) -> np.ndarray:
    s = np.asarray(state, dtype=float)

    def deriv(cur: np.ndarray) -> np.ndarray:
        r = cur[:2]
        v = cur[2:]
        a = two_body_acceleration(r, mu)
        return np.concatenate([v, a])

    k1 = deriv(s)
    k2 = deriv(s + 0.5 * dt * k1)
    k3 = deriv(s + 0.5 * dt * k2)
    k4 = deriv(s + dt * k3)
    return s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def propagate_orbit(
    r0: np.ndarray,
    v0: np.ndarray,
    mu: float,
    t_total: float,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    if dt <= 0.0 or t_total < 0.0:
        raise ValueError("dt must be positive and t_total must be non-negative.")

    n_steps = int(t_total // dt)
    times = np.empty(n_steps + 1, dtype=float)
    states = np.empty((n_steps + 1, 4), dtype=float)

    state = np.concatenate([
        np.asarray(r0, dtype=float),
        np.asarray(v0, dtype=float),
    ])
    t = 0.0
    times[0] = t
    states[0] = state

    for i in range(n_steps):
        state = rk4_step(state, dt, mu)
        t += dt
        times[i + 1] = t
        states[i + 1] = state

    remainder = t_total - n_steps * dt
    if remainder > 1e-12:
        state = rk4_step(state, remainder, mu)
        t = t_total
        times = np.append(times, t)
        states = np.vstack([states, state])

    return times, states
