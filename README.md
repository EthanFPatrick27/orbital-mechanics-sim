# 2D Orbital Mechanics Simulator

A custom 2D Keplerian two-body orbital mechanics simulator in Python built with hand-coded orbital element conversion and RK4 numerical integration, paired with an interactive Streamlit and Matplotlib UI.

## Project Structure

- `app.py`: Streamlit application with sidebar initial conditions, Matplotlib trajectory plot, and orbital element readouts.
- `src/orbital_sim.py`: Core physics module (`G`, `EARTH_MASS`, `EARTH_RADIUS`, `mu_from_mass`, `OrbitalElements`, `compute_elements`, `two_body_acceleration`, `rk4_step`, `propagate_orbit`).
- `src/__init__.py`: Package exports for `src`.
- `requirements.txt`: Project dependencies (`numpy`, `matplotlib`, `streamlit`).

## Setup & Run

From the repository root with your virtual environment activated:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py