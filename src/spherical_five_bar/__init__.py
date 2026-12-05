"""Spherical five-bar kinematics (SO(3) unit-vector model)."""

from spherical_five_bar.geometry import spherical_to_tip, tip_to_spherical
from spherical_five_bar.manipulability import (
    GlobalDexterityReport,
    ManipulabilityAnalysis,
    analyze_state,
    condition_index_omega,
    format_matrix,
    global_dexterity_omega,
)
from spherical_five_bar.mechanism import (
    IKSolution,
    MechanismParams,
    MechanismState,
    SphericalFiveBar,
)
from spherical_five_bar.params import (
    ALPHA_DEG_MIN,
    ANGLE_DEG_MAX,
    ANGLE_DEG_MIN,
    ANGLE_DEG_STEP,
    BETA_DEG_MIN,
    DegreesParams,
    defaults_deg,
    degrees_from_params,
    format_params_deg,
    params_from_degrees,
    try_build,
)
from spherical_five_bar.singularity import (
    DEFAULT_THRESHOLDS,
    SingularityFlags,
    SingularityThresholds,
)

__all__ = [
    "ALPHA_DEG_MIN",
    "ANGLE_DEG_MAX",
    "ANGLE_DEG_MIN",
    "ANGLE_DEG_STEP",
    "BETA_DEG_MIN",
    "DEFAULT_THRESHOLDS",
    "DegreesParams",
    "GlobalDexterityReport",
    "IKSolution",
    "ManipulabilityAnalysis",
    "MechanismParams",
    "MechanismState",
    "SingularityFlags",
    "SingularityThresholds",
    "SphericalFiveBar",
    "analyze_state",
    "condition_index_omega",
    "defaults_deg",
    "degrees_from_params",
    "format_matrix",
    "format_params_deg",
    "global_dexterity_omega",
    "params_from_degrees",
    "spherical_to_tip",
    "tip_to_spherical",
    "try_build",
]
