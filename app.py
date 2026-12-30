import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.orbital_sim import (
    EARTH_MASS,
    EARTH_RADIUS,
    compute_elements,
    mu_from_mass,
    propagate_orbit,
)

st.set_page_config(page_title="2D Orbital Mechanics Simulator", layout="wide")
st.title("2D Orbital Mechanics Simulator")

with st.sidebar:
    st.header("Initial Conditions")
    altitude_km = st.number_input("Initial altitude (km)", min_value=100.0, value=400.0, step=50.0)
    mu_default = mu_from_mass(EARTH_MASS)
    v_circ_km_s = np.sqrt(mu_default / (EARTH_RADIUS + altitude_km * 1e3)) / 1e3

    speed_km_s = st.number_input(
        "Initial tangential speed (km/s)",
        min_value=0.1,
        value=float(round(v_circ_km_s, 3)),
        step=0.1,
    )
    duration_min = st.number_input("Simulation duration (min)", min_value=1.0, value=120.0, step=10.0)
    dt = st.number_input("RK4 time step dt (s)", min_value=0.5, value=10.0, step=1.0)

mu = mu_from_mass(EARTH_MASS)
r0 = np.array([EARTH_RADIUS + altitude_km * 1e3, 0.0], dtype=float)
v0 = np.array([0.0, speed_km_s * 1e3], dtype=float)

el_initial = compute_elements(r0, v0, mu)
times, states = propagate_orbit(r0, v0, mu, duration_min * 60.0, dt)
el_final = compute_elements(states[-1, :2], states[-1, 2:], mu)

rel_energy_err = abs(el_final.specific_energy - el_initial.specific_energy) / max(
    abs(el_initial.specific_energy), 1e-12
)

col_plot, col_stats = st.columns([2, 1])

with col_plot:
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    body = plt.Circle((0, 0), EARTH_RADIUS / 1e3, color="#2b6cb0", alpha=0.85, label="Earth")
    ax.add_patch(body)
    ax.plot(states[:, 0] / 1e3, states[:, 1] / 1e3, color="#e53e3e", linewidth=1.8, label="Trajectory")
    ax.scatter([r0[0] / 1e3], [r0[1] / 1e3], color="#1a202c", zorder=5, label="Start")

    ax.set_aspect("equal", "box")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")
    st.pyplot(fig)

with col_stats:
    st.subheader("Orbital Elements")
    st.metric("Regime", el_initial.regime)
    st.metric("Eccentricity", f"{el_initial.eccentricity:.5f}")
    if el_initial.semi_major_axis is not None:
        st.metric("Semi-major axis (km)", f"{el_initial.semi_major_axis / 1e3:,.1f}")
    else:
        st.metric("Semi-major axis (km)", "∞ (parabolic)")
    st.metric("Periapsis (km)", f"{el_initial.periapsis / 1e3:,.1f}")
    if el_initial.apoapsis is not None:
        st.metric("Apoapsis (km)", f"{el_initial.apoapsis / 1e3:,.1f}")
    else:
        st.metric("Apoapsis (km)", "None (unbound)")
    if el_initial.period is not None:
        st.metric("Period (min)", f"{el_initial.period / 60.0:.2f}")
    else:
        st.metric("Period (min)", "N/A")
    st.metric("Relative energy drift", f"{rel_energy_err:.2e}")