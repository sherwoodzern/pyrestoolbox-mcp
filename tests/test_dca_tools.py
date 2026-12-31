"""Tests for DCA (Decline Curve Analysis) tools."""

import pytest


@pytest.mark.anyio
async def test_arps_rate(mcp_client):
    """Test Arps decline rate calculation."""
    result = await mcp_client.call_tool(
        "arps_rate",
        {
            "request": {
                "qi": 1000.0,
                "di": 0.5,
                "b": 0.5,
                "t": [0, 30, 60, 90, 120, 180, 365],
            }
        },
    )
    result = result.structured_content
    assert "rate" in result
    rates = result["rate"]
    assert len(rates) == 7


@pytest.mark.anyio
async def test_arps_cumulative(mcp_client):
    """Test Arps cumulative production calculation."""
    result = await mcp_client.call_tool(
        "arps_cumulative",
        {
            "request": {
                "qi": 1000.0,
                "di": 0.5,
                "b": 0.5,
                "t": [30, 60, 90, 180, 365],
            }
        },
    )
    result = result.structured_content
    assert "cumulative" in result
    cum = result["cumulative"]
    assert len(cum) == 5
    assert cum[-1] > cum[0]


@pytest.mark.anyio
async def test_estimated_ultimate_recovery(mcp_client):
    """Test EUR calculation."""
    result = await mcp_client.call_tool(
        "estimated_ultimate_recovery",
        {
            "request": {
                "qi": 1000.0,
                "di": 0.5,
                "b": 0.5,
                "q_min": 10.0,
            }
        },
    )
    result = result.structured_content
    assert "eur" in result
    assert result["eur"] > 0


@pytest.mark.anyio
async def test_fit_decline(mcp_client):
    """Test decline curve fitting."""
    result = await mcp_client.call_tool(
        "fit_decline",
        {
            "request": {
                "time": [1, 2, 3, 6, 12, 18, 24, 36],
                "rates": [1000, 800, 650, 400, 200, 130, 90, 50],
            }
        },
    )
    result = result.structured_content
    assert "qi" in result
    assert "di" in result
    assert result["qi"] > 0
    assert result["di"] > 0


async def test_compare_decline_fits(mcp_client):
    """All three Arps models are fitted and agree with fit_decline for the same method."""
    data = {"time": [0, 1, 2, 3, 6, 12, 18, 24], "rates": [1000, 905, 819, 741, 549, 301, 165, 91]}
    result = await mcp_client.call_tool("compare_decline_fits", {"request": data})
    compared = result.structured_content
    assert [f["method"] for f in compared["fits"]] == ["exponential", "harmonic", "hyperbolic"]
    assert compared["highest_r_squared"] == "exponential"

    single = await mcp_client.call_tool(
        "fit_decline", {"request": {**data, "method": "hyperbolic"}}
    )
    hyperbolic = compared["fits"][2]
    for key in ("qi", "di", "b", "r_squared"):
        assert hyperbolic[key] == pytest.approx(single.structured_content[key])


async def test_holdback_decline_test(mcp_client):
    """On exact exponential data the exponential model predicts the held-back points."""
    time = list(range(12))
    rates = [1000.0 * 2.718281828459045 ** (-0.1 * t) for t in time]
    result = await mcp_client.call_tool(
        "holdback_decline_test", {"request": {"time": time, "rates": rates}}
    )
    data = result.structured_content
    assert data["fit_points"] == 9
    assert data["holdback"]["time"] == [9, 10, 11]
    assert data["lowest_error"] == "exponential"
    exponential = data["models"][0]
    assert exponential["predicted"] == pytest.approx(rates[9:])
    assert exponential["mean_abs_pct_error"] == pytest.approx(0.0, abs=1e-6)


async def test_auto_decline_forecast(mcp_client):
    """One call gives the same future forecast as the three separate steps."""
    time = list(range(24))
    rates = [1200.0 / (1.0 + 0.5 * 0.12 * t) ** 2 for t in time]
    auto = await mcp_client.call_tool(
        "auto_decline_forecast",
        {"request": {"time": time, "rates": rates, "forecast_time": 12}},
    )
    data = auto.structured_content
    assert data["fit"]["method"] == data["holdback_test"]["lowest_error"] == "hyperbolic"
    assert data["forecast"]["time"] == list(range(24, 36))

    fit = data["fit"]
    separate = await mcp_client.call_tool(
        "decline_forecast",
        {"request": {"method": "hyperbolic", "qi": fit["qi"], "di": fit["di"], "b": fit["b"], "t_end": 35}},
    )
    steps = separate.structured_content
    assert data["forecast"]["rate"] == pytest.approx(steps["rate"][23:])
    assert data["forecast"]["volume"] == pytest.approx(steps["volume"][23:])
    assert data["forecast"]["total_volume"] == pytest.approx(sum(steps["volume"][23:]))
    assert data["forecast"]["rate"] == pytest.approx(
        [1200.0 / (1.0 + 0.5 * 0.12 * t) ** 2 for t in range(24, 36)], rel=1e-3
    )


async def test_decline_forecast_volume_per_step(mcp_client):
    """Per-step volumes add up to the cumulative."""
    result = await mcp_client.call_tool(
        "decline_forecast",
        {"request": {"qi": 1000.0, "di": 0.05, "method": "exponential", "t_end": 12.0}},
    )
    data = result.structured_content
    assert len(data["volume"]) == len(data["time"])
    assert sum(data["volume"]) == pytest.approx(data["cumulative"][-1])


@pytest.mark.anyio
async def test_fit_decline_cumulative(mcp_client):
    """A straight rate-versus-cumulative line is an exponential decline with that slope."""
    cumulative = [0.0, 20000.0, 40000.0, 60000.0, 80000.0]
    rates = [1000.0 - 0.0035 * np_ for np_ in cumulative]
    result = await mcp_client.call_tool(
        "fit_decline_cumulative",
        {"request": {"cumulative_production": cumulative, "rates": rates, "method": "exponential"}},
    )
    data = result.structured_content
    assert data["method"] == "exponential"
    assert data["qi"] == pytest.approx(1000.0, rel=1e-3)
    assert data["di"] == pytest.approx(0.0035, rel=1e-3)
    assert data["r_squared"] == pytest.approx(1.0)


@pytest.mark.anyio
async def test_duong_rate(mcp_client):
    """The rate at t=1 is qi, and later rates follow the Duong equation."""
    import math

    qi, a, m = 1000.0, 1.5, 1.2
    result = await mcp_client.call_tool(
        "duong_rate", {"request": {"qi": qi, "a": a, "m": m, "t": [1.0, 100.0]}}
    )
    first, later = result.structured_content["rate"]
    assert first == pytest.approx(qi)
    assert later == pytest.approx(
        qi * 100.0**-m * math.exp(a / (1 - m) * (100.0 ** (1 - m) - 1))
    )


RATIO_X = [0.0, 1000.0, 2000.0, 3000.0, 4000.0]


@pytest.mark.anyio
async def test_fit_ratio_then_forecast(mcp_client):
    """A fitted linear ratio trend recovers its line, and the forecast evaluates it."""
    fit = await mcp_client.call_tool(
        "fit_ratio",
        {"request": {"x": RATIO_X, "ratio": [1.0 + 0.0005 * x for x in RATIO_X], "method": "linear"}},
    )
    data = fit.structured_content
    assert data["a"] == pytest.approx(1.0)
    assert data["b"] == pytest.approx(0.0005)
    assert data["r_squared"] == pytest.approx(1.0)

    forecast = await mcp_client.call_tool(
        "ratio_forecast",
        {"request": {"method": "linear", "a": data["a"], "b": data["b"], "x": [0.0, 2000.0, 6000.0]}},
    )
    assert forecast.structured_content["ratio"] == pytest.approx([1.0, 2.0, 4.0])
