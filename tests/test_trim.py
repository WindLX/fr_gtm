"""真实三轴力/力矩平衡、可选条件、阶数及生产布局映射回归。"""

from dataclasses import replace

import fly_ruler_core as fr
import numpy as np
import pytest
from fly_ruler_core import ModelSettings, compiler, runtime, targets
from fly_ruler_core.api.types import Signal

from fr_gtm import (
    AeroConfig,
    AeroResult,
    GTMConfig,
    GTMPaths,
    GTMSystem,
    JetCatThrottleLagConfig,
    aerodynamic_loads,
    init,
    read_observation,
    trim,
)


@pytest.mark.parametrize(
    "fullscale,second_order,gamma,psi,phi",
    [
        (True, False, 0.0, 0.0, 0.0),
        (False, False, 0.0, 0.0, 0.0),
        (True, True, 0.0, 10.0, 0.0),
        (True, False, 3.0, 20.0, 2.0),
        (True, False, None, 0.0, 0.0),
        (True, False, 0.0, None, 0.0),
        (True, False, 0.0, 0.0, None),
    ],
)
def test_complete_flight_trim(
    fullscale: bool,
    second_order: bool,
    gamma: float | None,
    psi: float | None,
    phi: float | None,
) -> None:
    cfg = GTMConfig.fullscale() if fullscale else GTMConfig.subscale()
    if second_order:
        cfg.engine = cfg.engine.model_copy(update={"lag": JetCatThrottleLagConfig()})
    model = runtime.bind(
        compiler.compile(
            compiler.prepare(GTMSystem.build("Root", cfg), settings=ModelSettings()),
            target=targets.numpy,
        )
    )
    tas = 100.0 if fullscale else 40.0
    result = trim(model, cfg, altitude=1000.0, tas=tas, gamma=gamma, psi=psi, phi=phi)
    assert result.success, result.solver.stats
    assert max(result.residuals.values()) < 1e-6
    evaluated = model.continuous_fn(0.0, result.x, result.xd, result.u, result.p)
    paths = GTMPaths()
    rates = model.xdot.read(evaluated.xdot, by="path")
    np.testing.assert_allclose(rates[paths.x.vel_body], 0.0, atol=1e-6)
    np.testing.assert_allclose(rates[paths.x.omega_body], 0.0, atol=1e-6)
    # 没有把正常前进错误约束为静止。
    assert np.linalg.norm(rates[paths.x.pos_ned]) > tas * 0.5
    obs = read_observation(model, evaluated.y)
    assert obs.tas_mps == pytest.approx(tas, abs=1e-6)
    assert obs.altitude_m == 1000.0
    if gamma is not None:
        assert obs.gamma_deg == pytest.approx(gamma, abs=1e-6)
    if psi is not None:
        assert obs.euler_deg[2] == pytest.approx(psi, abs=1e-6)
    if phi is not None:
        assert obs.euler_deg[0] == pytest.approx(phi, abs=1e-6)
    np.testing.assert_allclose(
        model.x.read(result.x, by="path")[paths.x.engine_lag],
        cfg.engine.lag.trim_state(obs.throttle_percent),
        atol=1e-6,
    )
    assert not replace(result, solver=result.solver._replace(success=False)).success


def test_trim_uses_provided_parameters_guess_and_casadi_layout() -> None:
    cfg = GTMConfig.fullscale()
    model = runtime.bind(
        compiler.compile(
            compiler.prepare(GTMSystem.build("Root", cfg), settings=ModelSettings()),
            target=targets.casadi,
        )
    )
    x, xd, u, p = init(
        model,
        cfg,
        airdata=(5.0, 0.0, 100.0),
        wind=(8.0, 35.0, 0.0),
        uncertainty={"weight": 0.05},
    )
    result = trim(model, cfg, altitude=1000.0, tas=100.0, p=p, guess=(x, xd, u))
    assert result.success, result.solver.stats
    np.testing.assert_array_equal(model.to_numpy(result.p), model.to_numpy(p))
    assert model.to_numpy(result.x).size == model.n_x
    with pytest.raises(ValueError, match="TAS"):
        trim(model, cfg, altitude=1000.0, tas=0.0)


def _shift_pitch_loads(
    cfg: AeroConfig,
    *,
    altitude: Signal,
    mach: Signal,
    qbar: Signal,
    alpha: Signal,
    beta: Signal,
    tas: Signal,
    pqr: Signal,
    surfaces: Signal,
    c_static_unc: Signal,
    c_e_unc: Signal,
    c_a_unc: Signal,
    c_r_unc: Signal,
) -> AeroResult:
    loads = aerodynamic_loads(
        cfg,
        altitude=altitude,
        mach=mach,
        qbar=qbar,
        alpha=alpha,
        beta=beta,
        tas=tas,
        pqr=pqr,
        surfaces=surfaces,
        c_static_unc=c_static_unc,
        c_e_unc=c_e_unc,
        c_a_unc=c_a_unc,
        c_r_unc=c_r_unc,
    )
    # 注入独立的俯仰力矩系数偏移；遗漏它会产生非零俯仰角加速度。
    delta_cm = 0.02
    return AeroResult(
        loads.coefficients + fr.math.vector([0, 0, 0, 0, delta_cm, 0]),
        loads.force,
        loads.moment + fr.math.vector([0, 1, 0]) * (delta_cm * cfg.S * cfg.Cbar * qbar),
        loads.reynolds,
    )


def test_custom_aero_trim_with_radian_output() -> None:
    cfg = GTMConfig.fullscale(output_angles="rad")
    model = runtime.bind(
        compiler.compile(
            compiler.prepare(
                GTMSystem.build("Root", cfg, aero_loads=_shift_pitch_loads),
                settings=ModelSettings(),
            ),
            target=targets.numpy,
        ),
    )
    gamma, psi, phi = 3.0, 20.0, 2.0
    result = trim(
        model,
        cfg,
        altitude=1000.0,
        tas=100.0,
        aero_loads=_shift_pitch_loads,
        gamma=gamma,
        psi=psi,
        phi=phi,
    )
    assert result.success, (result.solver.stats, result.residuals)
    probe = model.continuous_fn(0.0, result.x, result.xd, result.u, result.p)
    paths = GTMPaths()
    rates = model.xdot.read(probe.xdot, by="path")
    np.testing.assert_allclose(rates[paths.x.omega_body], 0.0, atol=1e-6)
    np.testing.assert_allclose(rates[paths.x.vel_body], 0.0, atol=1e-6)
    raw = model.y.read(probe.y, by="path")[paths.y.clean].reshape(-1)
    np.testing.assert_allclose(raw[[0, 7, 5]], np.deg2rad([3.0, 20.0, 2.0]), atol=1e-8)

    # 同一生产模型上漏传回调时，默认力矩求出的点不能冒充生产配平点。
    table_result = trim(
        model, cfg, altitude=1000.0, tas=100.0, gamma=gamma, psi=psi, phi=phi
    )
    assert not table_result.success
    assert table_result.residuals[paths.x.omega_body] > 1e-3
