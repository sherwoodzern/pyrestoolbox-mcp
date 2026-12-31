"""Brine properties calculation example.

This example demonstrates brine property calculations for various
salinities and dissolved gas conditions.
"""

import asyncio

from mcp import Client
from pyrestoolbox_mcp import mcp


async def brine_properties(client: Client, **request) -> dict:
    """Call calculate_brine_properties and return its result dictionary."""
    result = await client.call_tool("calculate_brine_properties", {"request": request})
    return result.structured_content


def print_properties(result: dict) -> None:
    """Print the main brine properties with their units."""
    units = result["units"]
    print(f"Density: {result['density']:.4f} {units['density']}")
    print(f"Viscosity: {result['viscosity']:.4f} {units['viscosity']}")
    print(f"Compressibility: {result['compressibility']:.2e} {units['compressibility']}")
    print(
        f"Formation Volume Factor: {result['formation_volume_factor']:.4f} "
        f"{units['formation_volume_factor']}"
    )


async def brine_properties_example():
    """Brine properties calculation examples."""
    async with Client(mcp) as client:
        print("=" * 80)
        print("Brine Properties Calculation Examples")
        print("=" * 80)

        print("\nExample 1: Fresh Water Properties")
        print("-" * 80)
        print("Pressure: 3000 psia, Temperature: 175 degF")
        print_properties(await brine_properties(client, p=3000.0, degf=175.0, wt=0.0))

        print("\nExample 2: Saline Brine (5% NaCl)")
        print("-" * 80)
        print("Pressure: 3000 psia, Temperature: 175 degF, Salinity: 5% NaCl")
        print_properties(await brine_properties(client, p=3000.0, degf=175.0, wt=5.0))

        print("\nExample 3: Methane-Saturated Brine")
        print("-" * 80)
        print("Pressure: 3000 psia, Temperature: 175 degF")
        print("Salinity: 3% NaCl, CH4: Saturated")
        print_properties(await brine_properties(client, p=3000.0, degf=175.0, wt=3.0, ch4=1.0))

        print("\nExample 4: Pressure and Temperature Effects")
        print("-" * 80)
        pressures = [1000.0, 2000.0, 3000.0, 4000.0, 5000.0]
        print("\nBrine Density (lb/cuft) vs Pressure and Temperature:")
        print(f"{'T (degF)':>10}" + "".join(f" | P={p:4.0f}" for p in pressures))
        for temp in [100.0, 150.0, 200.0, 250.0]:
            result = await brine_properties(client, p=pressures, degf=temp, wt=5.0)
            print(f"{temp:10.0f}" + "".join(f" | {den:7.4f}" for den in result["density"]))

        print("\nExample 5: Salinity Effects on Brine Properties")
        print("-" * 80)
        print(f"{'Salinity (%NaCl)':>18} | {'Density (lb/cuft)':>17} | {'Viscosity (cP)':>15}")
        print("-" * 57)
        for wt in [0.0, 1.0, 3.0, 5.0, 10.0, 15.0, 20.0]:
            result = await brine_properties(client, p=3000.0, degf=175.0, wt=wt)
            print(f"{wt:18.1f} | {result['density']:17.4f} | {result['viscosity']:15.4f}")

        print("\n" + "=" * 80)
        print("Brine Properties Examples completed successfully!")
        print("=" * 80)


if __name__ == "__main__":
    asyncio.run(brine_properties_example())
