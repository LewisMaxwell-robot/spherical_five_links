# Spherical Five-Bar Kinematics

Unit-vector / SO(3) kinematics for a 2-DOF spherical five-bar mechanism, with closed-form FK/IK, Jacobian singularity metrics, and a Dash verification UI.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# Isolates the venv from ROS PYTHONPATH (needed if you source /opt/ros/humble/setup.bash)
cp packaging/_sfl_path_filter.py packaging/sfl_path_filter.pth .venv/lib/python3.10/site-packages/
```

## Tests

```bash
pytest -q
```

## Dash app

```bash
spherical-five-bar-dash
# or: python -m app.dash_app
```

Open `http://127.0.0.1:8050`. Sliders drive $\theta_1,\theta_4$; the app runs FK → IK roundtrip, lists elbow branches, and flags singularities.

## Defaults

| Parameter | Value |
|-----------|-------|
| $\alpha_1..\alpha_4$ | $60^\circ$ |
| $\beta$ | $90^\circ$ |
| `assembly_mode` | `+1` |

Public API uses **radians**; the Dash UI uses **degrees**.
