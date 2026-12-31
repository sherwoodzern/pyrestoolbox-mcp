"""Tests for geomechanics calculation tools via MCP client."""

import math

import pytest


@pytest.mark.anyio
async def test_vertical_stress_onshore(mcp_client):
    """Test onshore vertical stress calculation."""
    result = await mcp_client.call_tool(
        "geomech_vertical_stress",
        {
            "request": {
                "depth": 10000.0,
                "water_depth": 0.0,
                "avg_density": 144.0,
                "water_density": 64.0,
            }
        },
    )
    result = result.structured_content
    assert "value" in result
    assert "gradient" in result
    assert result["value"] > 0
    assert 0.9 < result["gradient"] < 1.1


@pytest.mark.anyio
async def test_vertical_stress_offshore(mcp_client):
    """Test offshore vertical stress with water column."""
    result = await mcp_client.call_tool(
        "geomech_vertical_stress",
        {
            "request": {
                "depth": 10000.0,
                "water_depth": 2000.0,
                "avg_density": 144.0,
                "water_density": 64.0,
            }
        },
    )
    result = result.structured_content
    assert result["value"] > 0
    assert 0.8 < result["gradient"] < 1.0


@pytest.mark.anyio
async def test_pore_pressure_eaton_sonic(mcp_client):
    """Test Eaton's method with sonic data showing overpressure."""
    result = await mcp_client.call_tool(
        "geomech_pore_pressure_eaton",
        {
            "request": {
                "depth": 10000.0,
                "observed_value": 100.0,
                "normal_value": 70.0,
                "overburden_psi": 10400.0,
                "eaton_exponent": 3.0,
                "method": "sonic",
            }
        },
    )
    result = result.structured_content
    assert result["value"] > 0
    assert result["gradient"] > 0.465
    assert result["overpressure"] > 0


@pytest.mark.anyio
async def test_pore_pressure_eaton_resistivity(mcp_client):
    """Test Eaton's method with resistivity data."""
    result = await mcp_client.call_tool(
        "geomech_pore_pressure_eaton",
        {
            "request": {
                "depth": 10000.0,
                "observed_value": 5.0,
                "normal_value": 10.0,
                "overburden_psi": 10400.0,
                "eaton_exponent": 1.2,
                "method": "resistivity",
            }
        },
    )
    result = result.structured_content
    assert result["value"] > 0
    assert result["gradient"] > 0


@pytest.mark.anyio
async def test_effective_stress_scalar(mcp_client):
    """Test effective stress with scalar inputs."""
    result = await mcp_client.call_tool(
        "geomech_effective_stress",
        {
            "request": {
                "total_stress": 10400.0,
                "pore_pressure": 4680.0,
                "biot_coefficient": 1.0,
            }
        },
    )
    result = result.structured_content
    assert isinstance(result["value"], float)
    assert abs(result["value"] - 5720.0) < 100


@pytest.mark.anyio
async def test_effective_stress_array(mcp_client):
    """Test effective stress with array inputs."""
    result = await mcp_client.call_tool(
        "geomech_effective_stress",
        {
            "request": {
                "total_stress": [10000.0, 10400.0, 10800.0],
                "pore_pressure": [4500.0, 4680.0, 4860.0],
                "biot_coefficient": 0.9,
            }
        },
    )
    result = result.structured_content
    assert isinstance(result["value"], list)
    assert len(result["value"]) == 3
    assert all(v > 0 for v in result["value"])


@pytest.mark.anyio
async def test_horizontal_stress_normal(mcp_client):
    """Test horizontal stress in normal faulting regime."""
    result = await mcp_client.call_tool(
        "geomech_horizontal_stress",
        {
            "request": {
                "vertical_stress": 10400.0,
                "pore_pressure": 4680.0,
                "poisson_ratio": 0.25,
                "tectonic_factor": 0.0,
                "biot_coefficient": 1.0,
            }
        },
    )
    result = result.structured_content
    assert result["sigma_h_min"] > 0
    assert result["sigma_h_max"] >= result["sigma_h_min"]
    assert result["stress_regime"] == "normal"


@pytest.mark.anyio
async def test_horizontal_stress_strike_slip(mcp_client):
    """Test horizontal stress in strike-slip regime."""
    result = await mcp_client.call_tool(
        "geomech_horizontal_stress",
        {
            "request": {
                "vertical_stress": 10400.0,
                "pore_pressure": 4680.0,
                "poisson_ratio": 0.25,
                "tectonic_factor": 0.5,
                "biot_coefficient": 1.0,
            }
        },
    )
    result = result.structured_content
    assert result["stress_regime"] == "strike-slip"


@pytest.mark.anyio
async def test_elastic_moduli_E_nu(mcp_client):
    """Test conversion from Young's modulus and Poisson's ratio."""
    result = await mcp_client.call_tool(
        "geomech_elastic_moduli_conversion",
        {
            "request": {
                "youngs_modulus": 1000000.0,
                "poisson_ratio": 0.25,
            }
        },
    )
    result = result.structured_content
    assert all(
        k in result
        for k in [
            "youngs_modulus",
            "bulk_modulus",
            "shear_modulus",
            "poisson_ratio",
            "lame_parameter",
        ]
    )
    assert result["youngs_modulus"] == 1000000.0
    assert result["poisson_ratio"] == 0.25
    assert result["shear_modulus"] > 0
    assert result["bulk_modulus"] > 0


@pytest.mark.anyio
async def test_elastic_moduli_K_G(mcp_client):
    """Test conversion from bulk and shear moduli."""
    result = await mcp_client.call_tool(
        "geomech_elastic_moduli_conversion",
        {
            "request": {
                "bulk_modulus": 666667.0,
                "shear_modulus": 400000.0,
            }
        },
    )
    result = result.structured_content
    assert result["youngs_modulus"] > 0
    assert 0 < result["poisson_ratio"] < 0.5


@pytest.mark.anyio
async def test_rock_strength_mohr_coulomb(mcp_client):
    """Test Mohr-Coulomb failure criterion."""
    result = await mcp_client.call_tool(
        "geomech_rock_strength_mohr_coulomb",
        {
            "request": {
                "cohesion": 500.0,
                "friction_angle": 30.0,
                "effective_stress_min": 2000.0,
            }
        },
    )
    result = result.structured_content
    assert result["max_principal_stress"] > 0
    assert result["unconfined_strength"] > 0
    assert result["q_factor"] > 1.0
    assert result["shear_strength"] > 500.0


@pytest.mark.anyio
async def test_dynamic_to_static_moduli(mcp_client):
    """Test Eissa-Kazi correlation for sandstone."""
    result = await mcp_client.call_tool(
        "geomech_dynamic_to_static_moduli",
        {
            "request": {
                "dynamic_youngs": 1500000.0,
                "dynamic_poisson": 0.20,
                "correlation": "eissa_kazi",
                "lithology": "sandstone",
            }
        },
    )
    result = result.structured_content
    assert result["static_youngs"] < 1500000.0
    assert result["static_poisson"] < 0.20
    assert 0.4 < result["correction_factor"] < 0.8


@pytest.mark.anyio
async def test_breakout_width(mcp_client):
    """Test breakout calculation for stable wellbore."""
    result = await mcp_client.call_tool(
        "geomech_breakout_width",
        {
            "request": {
                "sigma_h_max": 8500.0,
                "sigma_h_min": 7500.0,
                "pore_pressure": 4680.0,
                "mud_weight": 12.0,
                "wellbore_azimuth": 45.0,
                "ucs": 3000.0,
                "friction_angle": 30.0,
            }
        },
    )
    result = result.structured_content
    assert "breakout_width" in result
    assert "failure_status" in result
    assert result["breakout_width"] >= 0


@pytest.mark.anyio
async def test_fracture_gradient_eaton(mcp_client):
    """Test fracture gradient using Eaton method."""
    result = await mcp_client.call_tool(
        "geomech_fracture_gradient",
        {
            "request": {
                "depth": 10000.0,
                "vertical_stress": 10400.0,
                "pore_pressure": 4680.0,
                "poisson_ratio": 0.25,
                "method": "eaton",
            }
        },
    )
    result = result.structured_content
    assert result["fracture_pressure"] > 4680.0
    assert 0.5 < result["fracture_gradient"] < 1.0
    assert result["equivalent_mud_weight"] > 0


@pytest.mark.anyio
async def test_mud_weight_window(mcp_client):
    """Test safe mud weight window."""
    result = await mcp_client.call_tool(
        "geomech_safe_mud_weight_window",
        {
            "request": {
                "pore_pressure": 4680.0,
                "fracture_pressure": 7800.0,
                "depth": 10000.0,
                "safety_margin_overbalance": 0.5,
                "safety_margin_fracture": 0.5,
            }
        },
    )
    result = result.structured_content
    assert result["max_mud_weight"] > result["min_mud_weight"]
    assert result["window_width"] > 0


@pytest.mark.anyio
async def test_critical_mud_weight(mcp_client):
    """Test critical mud weight for collapse prevention."""
    result = await mcp_client.call_tool(
        "geomech_critical_mud_weight_collapse",
        {
            "request": {
                "sigma_h_max": 8500.0,
                "sigma_h_min": 6500.0,
                "pore_pressure": 4680.0,
                "cohesion": 500.0,
                "friction_angle": 30.0,
                "wellbore_azimuth": 45.0,
                "wellbore_inclination": 0.0,
                "depth": 10000.0,
            }
        },
    )
    result = result.structured_content
    assert result["critical_mud_weight"] > 0
    assert result["collapse_pressure"] > 4680.0


@pytest.mark.anyio
async def test_reservoir_compaction(mcp_client):
    """Test reservoir compaction from pressure depletion."""
    result = await mcp_client.call_tool(
        "geomech_reservoir_compaction",
        {
            "request": {
                "pressure_drop": 1000.0,
                "reservoir_thickness": 100.0,
                "youngs_modulus": 500000.0,
                "poisson_ratio": 0.25,
                "biot_coefficient": 1.0,
            }
        },
    )
    result = result.structured_content
    assert result["compaction"] > 0
    assert result["subsidence"] > 0
    assert result["subsidence"] < result["compaction"]
    assert result["strain"] > 0


@pytest.mark.anyio
async def test_pore_compressibility(mcp_client):
    """Test pore compressibility from elastic moduli."""
    result = await mcp_client.call_tool(
        "geomech_pore_compressibility",
        {
            "request": {
                "porosity": 0.20,
                "youngs_modulus": 500000.0,
                "poisson_ratio": 0.25,
                "grain_compressibility": 3e-7,
            }
        },
    )
    result = result.structured_content
    assert result["pore_compressibility"] > 0
    assert result["bulk_compressibility"] > 0
    assert result["pore_compressibility"] > result["bulk_compressibility"]


@pytest.mark.anyio
async def test_leak_off_pressure(mcp_client):
    """Test LOT analysis."""
    result = await mcp_client.call_tool(
        "geomech_leak_off_pressure",
        {
            "request": {
                "leak_off_pressure": 2500.0,
                "mud_weight": 9.0,
                "test_depth": 10000.0,
                "pore_pressure": 4680.0,
                "test_type": "LOT",
            }
        },
    )
    result = result.structured_content
    assert result["sigma_h_min"] > 0
    assert result["sigma_h_min"] > 4680.0
    assert result["fracture_gradient"] > 0
    assert result["breakdown_pressure"] is not None


@pytest.mark.anyio
async def test_fracture_width_pkn(mcp_client):
    """Test PKN fracture width model."""
    result = await mcp_client.call_tool(
        "geomech_hydraulic_fracture_width",
        {
            "request": {
                "net_pressure": 500.0,
                "fracture_height": 100.0,
                "fracture_half_length": 500.0,
                "youngs_modulus": 1000000.0,
                "poisson_ratio": 0.25,
                "model": "PKN",
            }
        },
    )
    result = result.structured_content
    assert result["avg_width"] > 0
    assert result["max_width"] > result["avg_width"]
    assert result["model_used"] == "PKN"


@pytest.mark.anyio
async def test_fracture_width_kgd(mcp_client):
    """Test KGD fracture width model."""
    result = await mcp_client.call_tool(
        "geomech_hydraulic_fracture_width",
        {
            "request": {
                "net_pressure": 500.0,
                "fracture_height": 100.0,
                "fracture_half_length": 500.0,
                "youngs_modulus": 1000000.0,
                "poisson_ratio": 0.25,
                "model": "KGD",
            }
        },
    )
    result = result.structured_content
    assert result["avg_width"] > 0
    assert result["max_width"] > result["avg_width"]
    assert result["model_used"] == "KGD"


STRESSES = {"sigma_h_max": 8000.0, "sigma_h_min": 7000.0, "pore_pressure": 4500.0}


async def call(mcp_client, tool, request):
    """Call a geomechanics tool and return its result dictionary."""
    result = await mcp_client.call_tool(tool, {"request": request})
    assert not result.is_error, result.content[0].text
    return result.structured_content


@pytest.mark.anyio
async def test_stress_polygon_frictional_limits(mcp_client):
    """Stress bounds follow the frictional limit ratio (sqrt(mu^2 + 1) + mu)^2."""
    data = await call(
        mcp_client, "geomech_stress_polygon", {"vertical_stress": 10000.0, "pore_pressure": 4500.0}
    )
    ratio = ((0.6**2 + 1) ** 0.5 + 0.6) ** 2
    assert data["stress_ratio_limit"] == pytest.approx(ratio)
    assert data["normal_faulting"]["sigma_h_min_range"] == pytest.approx(
        [5500.0 / ratio + 4500.0, 10000.0]
    )
    assert data["reverse_faulting"]["sigma_H_max_range"] == pytest.approx(
        [10000.0, 5500.0 * ratio + 4500.0]
    )


@pytest.mark.anyio
async def test_sand_production_stronger_rock_allows_more_drawdown(mcp_client):
    """Weak rock allows no drawdown; strong rock allows some and lowers the sanding risk."""

    async def sand(ucs, cohesion):
        return await call(
            mcp_client,
            "geomech_sand_production",
            {**STRESSES, "ucs": ucs, "cohesion": cohesion, "friction_angle": 30.0,
             "permeability": 100.0, "porosity": 0.2},
        )

    weak, strong = await sand(3000.0, 800.0), await sand(12000.0, 3000.0)
    assert weak["critical_drawdown"] == 0.0
    assert strong["critical_drawdown"] > 0.0
    assert strong["critical_flowing_bhp"] == pytest.approx(4500.0 - strong["critical_drawdown"])
    assert strong["sanding_risk"] == "low"


@pytest.mark.anyio
async def test_fault_stability_slip_tendency(mcp_client):
    """Slip tendency is shear stress over effective normal stress on the fault."""
    data = await call(
        mcp_client,
        "geomech_fault_stability",
        {"sigma_1": 10000.0, "sigma_3": 6000.0, "pore_pressure": 4500.0,
         "fault_strike": 45.0, "fault_dip": 60.0},
    )
    effective_normal = data["normal_stress_on_fault"] - 4500.0
    assert data["slip_tendency"] == pytest.approx(data["shear_stress_on_fault"] / effective_normal)
    assert data["slip_tendency"] > 0.6
    assert data["stability_status"].startswith("unstable")


@pytest.mark.anyio
async def test_deviated_well_stress(mcp_client):
    """A vertical well keeps the vertical stress as its axial stress; rotation preserves the sum."""
    well = {"sigma_v": 10000.0, "sigma_h_max": 8000.0, "sigma_h_min": 7000.0,
            "sigma_h_max_azimuth": 90.0, "well_azimuth": 45.0, "pore_pressure": 4500.0,
            "mud_weight": 10.0, "depth": 10000.0}
    vertical = await call(mcp_client, "geomech_deviated_well_stress", {**well, "well_inclination": 0.0})
    inclined = await call(mcp_client, "geomech_deviated_well_stress", {**well, "well_inclination": 30.0})

    assert vertical["transformed_stresses"]["sigma_zz"] == pytest.approx(10000.0)
    assert vertical["mud_pressure"] == pytest.approx(0.052 * 10.0 * 10000.0)
    rotated = inclined["transformed_stresses"]
    assert rotated["sigma_xx"] + rotated["sigma_yy"] + rotated["sigma_zz"] == pytest.approx(25000.0)


@pytest.mark.anyio
async def test_tensile_failure_kirsch_initiation(mcp_client):
    """Fracture initiation is 3*shmin - sHmax - Pp plus tensile strength."""
    data = await call(mcp_client, "geomech_tensile_failure", {**STRESSES, "tensile_strength": 500.0})
    assert data["fracture_initiation_pressure"] == pytest.approx(3 * 7000.0 - 8000.0 - 4500.0 + 500.0)
    assert data["reopening_pressure"] == pytest.approx(3 * 7000.0 - 8000.0 - 4500.0)
    assert data["propagation_pressure"] == pytest.approx(7000.0)
    assert data["stress_anisotropy"] == pytest.approx(1000.0)


@pytest.mark.anyio
async def test_shear_failure_criteria(mcp_client):
    """Mohr-Coulomb strength is UCS + q*sigma_3 with q = tan^2(45 + phi/2)."""
    data = await call(
        mcp_client,
        "geomech_shear_failure_criteria",
        {"sigma_1": 10000.0, "sigma_2": 8000.0, "sigma_3": 6000.0,
         "ucs": 5000.0, "cohesion": 1500.0, "friction_angle": 30.0},
    )
    mohr = data["criteria_results"]["mohr_coulomb"]
    assert mohr["q_factor"] == pytest.approx(3.0)
    assert mohr["sigma_1_at_failure"] == pytest.approx(5000.0 + 3.0 * 6000.0)
    assert mohr["safety_factor"] == pytest.approx(2.3)
    assert set(data["criteria_results"]) == {"mohr_coulomb", "drucker_prager", "mogi_coulomb"}
    assert all(c["status"] == "stable" for c in data["criteria_results"].values())


@pytest.mark.anyio
async def test_breakout_stress_inversion(mcp_client):
    """The inverted maximum horizontal stress exceeds the minimum."""
    data = await call(
        mcp_client,
        "geomech_breakout_stress_inversion",
        {"breakout_width": 60.0, "sigma_v": 10000.0, "pore_pressure": 4500.0,
         "mud_weight": 10.0, "ucs": 8000.0, "friction_angle": 30.0, "depth": 10000.0},
    )
    assert data["estimated_sigma_h_max"] > data["estimated_sigma_h_min"] > 4500.0
    assert data["stress_ratio"] == pytest.approx(
        data["estimated_sigma_h_max"] / data["estimated_sigma_h_min"]
    )
    assert data["mud_pressure"] == pytest.approx(5200.0)


@pytest.mark.anyio
async def test_breakdown_pressure(mcp_client):
    """Impermeable breakdown is the Kirsch value, and closure is the minimum horizontal stress."""
    data = await call(mcp_client, "geomech_breakdown_pressure", STRESSES)
    assert data["breakdown_impermeable"] == pytest.approx(3 * 7000.0 - 8000.0 - 4500.0)
    assert data["closure_pressure"] == pytest.approx(7000.0)


@pytest.mark.anyio
async def test_stress_path_depletion(mcp_client):
    """Horizontal stress falls by alpha*(1-2v)/(1-v) times the pore pressure drop."""
    data = await call(
        mcp_client,
        "geomech_stress_path",
        {"initial_pore_pressure": 4500.0, "final_pore_pressure": 3000.0,
         "vertical_stress": 10000.0, "initial_sigma_h": 7000.0, "poisson_ratio": 0.25},
    )
    coefficient = (1 - 2 * 0.25) / (1 - 0.25)
    assert data["operation"] == "depletion"
    assert data["stress_path_coefficient"] == pytest.approx(coefficient)
    assert data["final_sigma_h"] == pytest.approx(7000.0 - coefficient * 1500.0)
    assert data["delta_effective_stress_v"] == pytest.approx(1500.0)


@pytest.mark.anyio
async def test_thermal_stress(mcp_client):
    """Thermal stress is E*alpha*dT/(1-v): negative for cooling, positive for heating."""

    async def thermal(delta_t):
        data = await call(
            mcp_client,
            "geomech_thermal_stress",
            {"temperature_change": delta_t, "youngs_modulus": 2e6, "poisson_ratio": 0.25},
        )
        return data["thermal_stress"]

    cooling, heating = await thermal(-50.0), await thermal(50.0)
    assert cooling == pytest.approx(-2e6 * 6e-6 * 50.0 / 0.75)
    assert heating == pytest.approx(-cooling)


@pytest.mark.anyio
async def test_ucs_from_youngs_modulus(mcp_client):
    """The Chang correlation gives UCS in psi from Young's modulus in psi."""
    data = await call(
        mcp_client,
        "geomech_ucs_from_logs",
        {"youngs_modulus": 2e6, "correlation": "chang", "lithology": "general"},
    )
    assert data["ucs"] == pytest.approx((2.28 + 4.1089 * 2e6 / 145038) * 145.038)
    assert data["cohesion_estimate"] == pytest.approx(data["ucs"] / 3.5)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "correlation, lithology, strength_mpa",
    [
        ("mcnally", "sandstone", 1200 * math.exp(-0.036 * 80.0)),
        ("horsrud", "shale", 0.77 * (304.8 / 80.0) ** 2.93),
        ("lal", "shale", 10 * (304.8 / 80.0 - 1)),
    ],
)
async def test_ucs_from_sonic_is_in_psi(mcp_client, correlation, lithology, strength_mpa):
    """Sonic correlations give MPa, which the tool reports in psi within the typical range."""
    data = await call(
        mcp_client,
        "geomech_ucs_from_logs",
        {"sonic_dt": 80.0, "correlation": correlation, "lithology": lithology},
    )
    low, high = data["typical_range_psi"]
    assert data["ucs"] == pytest.approx(strength_mpa * 145.038)
    assert low <= data["ucs"] <= high


@pytest.mark.anyio
async def test_critical_drawdown(mcp_client):
    """Stronger rock allows more drawdown, and the safe drawdown is 80% of critical."""

    async def drawdown(ucs, cohesion):
        return await call(
            mcp_client,
            "geomech_critical_drawdown",
            {"sigma_h_max": 8000.0, "sigma_h_min": 7000.0, "reservoir_pressure": 4500.0,
             "ucs": ucs, "cohesion": cohesion, "friction_angle": 30.0},
        )

    weak, strong = await drawdown(3000.0, 800.0), await drawdown(12000.0, 3000.0)
    assert weak["critical_drawdown"] == 0.0
    assert strong["critical_drawdown"] > 0.0
    assert strong["safe_drawdown_80pct"] == pytest.approx(0.8 * strong["critical_drawdown"])
    assert strong["critical_flowing_bhp"] == pytest.approx(4500.0 - strong["critical_drawdown"])
