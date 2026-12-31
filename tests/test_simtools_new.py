"""Tests for new Simtools functions."""

import pytest


@pytest.mark.anyio
async def test_fit_relative_permeability(mcp_client):
    """Test relative permeability curve fitting."""
    result = await mcp_client.call_tool(
        "fit_relative_permeability",
        {
            "request": {
                "sw": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                "kr": [0.0, 0.01, 0.05, 0.15, 0.4, 1.0],
                "krfamily": "COR",
                "krmax": 1.0,
                "sw_min": 0.0,
                "sw_max": 1.0,
            }
        },
    )
    result = result.structured_content
    assert isinstance(result, dict)


@pytest.mark.anyio
async def test_fit_relative_permeability_best(mcp_client):
    """Test best-fit relative permeability model selection."""
    result = await mcp_client.call_tool(
        "fit_relative_permeability_best",
        {
            "request": {
                "sw": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                "kr": [0.0, 0.01, 0.05, 0.15, 0.4, 1.0],
                "krmax": 1.0,
                "sw_min": 0.0,
                "sw_max": 1.0,
            }
        },
    )
    result = result.structured_content
    assert isinstance(result, dict)


@pytest.mark.anyio
async def test_check_let_physical(mcp_client):
    """Test LET physical validity check."""
    result = await mcp_client.call_tool(
        "check_let_physical",
        {
            "request": {
                "s": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                "L": 2.0,
                "E": 1.0,
                "T": 2.0,
            }
        },
    )
    result = result.structured_content
    assert "is_physical" in result
    assert isinstance(result["is_physical"], bool)


@pytest.mark.anyio
async def test_evaluate_jerauld(mcp_client):
    """Test Jerauld relative permeability evaluation."""
    result = await mcp_client.call_tool(
        "evaluate_jerauld",
        {
            "request": {
                "s": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                "a": 0.5,
                "b": 0.3,
            }
        },
    )
    result = result.structured_content
    assert "kr" in result
    assert len(result["kr"]) == 6


@pytest.mark.anyio
async def test_generate_pvtw_table(mcp_client):
    """Test PVTW table generation."""
    result = await mcp_client.call_tool(
        "generate_pvtw_table",
        {
            "request": {
                "pi": 4000.0,
                "degf": 200.0,
                "wt": 5.0,
                "nrows": 10,
            }
        },
    )
    result = result.structured_content
    assert isinstance(result, dict)


@pytest.mark.anyio
async def test_generate_black_oil_table_og(mcp_client):
    """The table has the requested rows in rising pressure order, with Rs never falling."""
    result = await mcp_client.call_tool(
        "generate_black_oil_table_og",
        {
            "request": {
                "pi": 4000.0,
                "api": 35.0,
                "degf": 180.0,
                "sg_g": 0.75,
                "pmax": 5000.0,
                "pb": 3500.0,
                "nrows": 10,
            }
        },
    )
    data = result.structured_content
    pressures = [row["Pressure (psia)"] for row in data["bot"]]
    rs = [row["Rs (mscf/stb)"] for row in data["bot"]]
    assert len(data["bot"]) == 10
    assert pressures == sorted(pressures)
    assert pressures[0] == pytest.approx(25.0)
    assert all(later >= earlier for earlier, later in zip(rs, rs[1:]))
    assert data["pb"] == pytest.approx(3500.0)
    assert max(rs) * 1000 == pytest.approx(data["rsb"], rel=1e-3)


PRT_FILE = """ INTERSECT is a mark of Chevron Corporation, Total S.A. and Schlumberger
 MaxNewtons                    | Maximum number of nonlinear iterations | - | 2 |
 REPORT   Nonlinear convergence at time 10.0 days
 | It | Max well dP | Max grid dP | Max dS | Max dZ | Scale | Balance |
 | 1 | 9.0* PROD1 | 8.0* (10,5,3) | 0.5* (10,5,3) | 0.01 (1,1,1) | 1.0 x | 1.0 y |
 | 2 | 5.0* PROD1 | 3.0* (10,5,3) | 0.1 (1,1,1) | 0.01 (1,1,1) | 1.0 x | 1.0 y |
 |     |
 REPORT   Nonlinear convergence at time 20.0 days
 | It | Max well dP | Max grid dP | Max dS | Max dZ | Scale | Balance |
 | 1 | 9.0* PROD1 | 8.0* (10,5,3) | 0.5* (10,5,3) | 0.01 (1,1,1) | 1.0 x | 1.0 y |
 | 2 | 5.0* PROD1 | 3.0* (7,7,1) | 0.4* (7,7,1) | 0.01 (1,1,1) | 1.0 x | 1.0 y |
 |     |
 REPORT   Nonlinear convergence at time 30.0 days
 | It | Max well dP | Max grid dP | Max dS | Max dZ | Scale | Balance |
 | 1 | 0.1 PROD1 | 0.1 (1,1,1) | 0.1 (1,1,1) | 0.01 (1,1,1) | 1.0 x | 1.0 y |
 |     |
"""


@pytest.mark.anyio
async def test_extract_eclipse_problem_cells(mcp_client, tmp_path, capsys):
    """Entities out of tolerance in the last iteration of a failed timestep are counted."""
    prt = tmp_path / "CASE.PRT"
    prt.write_text(PRT_FILE)
    result = await mcp_client.call_tool(
        "extract_eclipse_problem_cells", {"request": {"filename": str(prt)}}
    )
    data = result.structured_content
    assert data["problems"]["well_pressure_change"] == [{"name": "PROD1", "count": 2}]
    assert sorted(p["name"] for p in data["problems"]["grid_pressure_change"]) == [
        "(10,5,3)",
        "(7,7,1)",
    ]
    assert data["problems"]["grid_saturation_change"] == [{"name": "(7,7,1)", "count": 1}]
    assert data["problems"]["grid_composition_change"] == []
    assert data["total_problems"] == 5
    assert capsys.readouterr().out == ""


@pytest.mark.anyio
async def test_extract_eclipse_problem_cells_rejects_other_files(mcp_client, tmp_path):
    """A file that is not an Intersect PRT file is a tool error."""
    prt = tmp_path / "OTHER.PRT"
    prt.write_text("not a print file\n")
    result = await mcp_client.call_tool(
        "extract_eclipse_problem_cells", {"request": {"filename": str(prt)}}
    )
    assert result.is_error


@pytest.fixture
def deck(tmp_path):
    """A deck with one include that exists, which itself includes one that does not."""
    (tmp_path / "CASE.DATA").write_text("RUNSPEC\nINCLUDE\n 'grid.inc' /\nEND\n")
    (tmp_path / "grid.inc").write_text("INCLUDE\n 'absent.inc' /\n")
    return tmp_path


@pytest.mark.anyio
async def test_validate_simulation_deck_reports_missing_include(mcp_client, deck, capsys):
    """Only the include that does not exist is reported, and the deck is incomplete."""
    result = await mcp_client.call_tool(
        "validate_simulation_deck", {"request": {"files2scrape": [str(deck / "CASE.DATA")]}}
    )
    data = result.structured_content
    assert data["missing_files"] == ["absent.inc"]
    assert data["deck_validation"]["status"] == "INCOMPLETE"
    assert data["zip_archives"] == []
    assert capsys.readouterr().out == ""


@pytest.mark.anyio
async def test_validate_simulation_deck_zips_complete_deck(mcp_client, deck):
    """A complete deck is valid, and its archive holds the deck and its includes."""
    import zipfile

    (deck / "absent.inc").write_text("-- now present\n")
    result = await mcp_client.call_tool(
        "validate_simulation_deck",
        {"request": {"files2scrape": [str(deck / "CASE.DATA")], "tozip": True}},
    )
    data = result.structured_content
    assert data["deck_validation"]["status"] == "VALID"
    assert data["missing_files"] == []
    (archive,) = data["zip_archives"]
    assert sorted(zipfile.ZipFile(archive).namelist()) == ["CASE.DATA", "absent.inc", "grid.inc"]


@pytest.mark.anyio
async def test_validate_simulation_deck_missing_deck_is_an_error(mcp_client, tmp_path):
    """A deck file that does not exist is a tool error."""
    result = await mcp_client.call_tool(
        "validate_simulation_deck", {"request": {"files2scrape": [str(tmp_path / "NONE.DATA")]}}
    )
    assert result.is_error
