"""NASA Generic Transport Model（GTM）的 FlyRuler 实现。

本包提供 GTMSystem、配置、路径目录、初值、观测解析与配平。
角度观测默认用度，可在构建时切换弧度。
"""

from .components.aero import AerodynamicLoads, AeroResult, aerodynamic_loads
from .config import (
    ActuatorConfig,
    AeroConfig,
    AircraftConfig,
    EngineConfig,
    EngineLoadsConfig,
    FirstOrderThrottleLagConfig,
    GTMConfig,
    JetCatThrottleLagConfig,
    Mode,
    SensorConfig,
    SensorSingleConfig,
    WindConfig,
)
from .init import (
    Initializer,
    Observation,
    Uncertainty,
    build_input,
    init,
    read_observation,
    sample_disturbance,
    sample_sensor_noise,
)
from .layout import (
    D_DIM,
    D_INDEX,
    N_DIM,
    N_INDEX,
    U_DIM,
    U_INDEX,
    Y_DIM,
    Y_INDEX,
    GTMPaths,
    OutputAngles,
)
from .system import GTMSystem
from .trim import GTMTrimResult, trim

__all__ = [
    "ActuatorConfig",
    "AeroConfig",
    "AerodynamicLoads",
    "AeroResult",
    "aerodynamic_loads",
    "OutputAngles",
    "AircraftConfig",
    "EngineConfig",
    "EngineLoadsConfig",
    "JetCatThrottleLagConfig",
    "FirstOrderThrottleLagConfig",
    "GTMConfig",
    "GTMSystem",
    "trim",
    "GTMTrimResult",
    "init",
    "Initializer",
    "build_input",
    "sample_disturbance",
    "sample_sensor_noise",
    "read_observation",
    "Observation",
    "Uncertainty",
    "GTMPaths",
    "U_INDEX",
    "U_DIM",
    "D_INDEX",
    "D_DIM",
    "Y_INDEX",
    "Y_DIM",
    "N_INDEX",
    "N_DIM",
    "Mode",
    "SensorConfig",
    "SensorSingleConfig",
    "WindConfig",
]
