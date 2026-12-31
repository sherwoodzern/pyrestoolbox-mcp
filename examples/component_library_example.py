"""Component library access example.

This example demonstrates accessing critical properties for
hydrocarbon components from the component database.
"""

import asyncio

from mcp import Client
from pyrestoolbox_mcp import mcp

from helpers import call_tool

RANKINE_OFFSET = 459.67


async def component_properties(client: Client, component: str, eos: str = "PR79") -> dict:
    """Return the properties dictionary for one component."""
    result = await call_tool(
        client, "get_component_properties", {"component": component, "eos": eos}
    )
    return result["properties"]


async def component_library_example():
    """Component library access examples."""
    async with Client(mcp) as client:
        print("=" * 80)
        print("Component Library Access Examples")
        print("=" * 80)

        print("\nExample 1: Methane (C1) Properties")
        print("-" * 80)
        props = await component_properties(client, "C1")
        tc = props["critical_temperature_degR"]
        print("Component: C1")
        print("EOS Model: PR79")
        print("\nCritical Properties:")
        print(f"  Molecular Weight: {props['molecular_weight_lb_lbmol']:.4f} lb/lbmol")
        print(f"  Critical Temperature: {tc:.2f} degR ({tc - RANKINE_OFFSET:.2f} degF)")
        print(f"  Critical Pressure: {props['critical_pressure_psia']:.2f} psia")
        print(f"  Critical Compressibility: {props['critical_compressibility']:.4f}")
        print(f"  Critical Volume: {props['critical_volume_cuft_lbmol']:.4f} cuft/lbmol")
        print("\nThermodynamic Properties:")
        print(f"  Acentric Factor: {props['acentric_factor']:.4f}")
        print(f"  Normal Boiling Point: {props['boiling_point_degR'] - RANKINE_OFFSET:.2f} degF")
        print(f"  Specific Gravity: {props['specific_gravity']:.4f}")

        print("\nExample 2: Compare Light Hydrocarbons")
        print("-" * 80)
        print(f"{'Component':>12} | {'MW':>8} | {'Tc (degR)':>12} | {'Pc (psia)':>12} | {'Acentric':>10}")
        print("-" * 65)
        for comp in ["C1", "C2", "C3", "n-C4", "n-C5"]:
            props = await component_properties(client, comp)
            print(
                f"{comp:>12} | {props['molecular_weight_lb_lbmol']:8.2f} | "
                f"{props['critical_temperature_degR']:12.2f} | "
                f"{props['critical_pressure_psia']:12.2f} | {props['acentric_factor']:10.4f}"
            )

        print("\nExample 3: Compare EOS Models for Propane")
        print("-" * 80)
        print(f"{'Model':>8} | {'Acentric':>10} | {'Tb (degF)':>12} | {'SpGr':>8}")
        print("-" * 45)
        for eos in ["PR79", "PR77", "SRK", "RK"]:
            props = await component_properties(client, "C3", eos)
            print(
                f"{eos:>8} | {props['acentric_factor']:10.4f} | "
                f"{props['boiling_point_degR'] - RANKINE_OFFSET:12.2f} | "
                f"{props['specific_gravity']:8.4f}"
            )

        for title, components in (
            ("Example 4: Aromatic Components", ["BENZENE", "TOLUENE", "m-XYLENE"]),
            ("Example 5: Non-Hydrocarbon Components", ["N2", "CO2", "H2S", "H2O"]),
        ):
            print(f"\n{title}")
            print("-" * 80)
            print(f"{'Component':>12} | {'MW':>8} | {'Tc (degR)':>12} | {'Pc (psia)':>12}")
            print("-" * 50)
            for comp in components:
                props = await component_properties(client, comp)
                print(
                    f"{comp:>12} | {props['molecular_weight_lb_lbmol']:8.2f} | "
                    f"{props['critical_temperature_degR']:12.2f} | "
                    f"{props['critical_pressure_psia']:12.2f}"
                )

        print("\nExample 6: Heavy Normal Paraffins")
        print("-" * 80)
        print(f"{'Component':>12} | {'MW':>8} | {'Tc (degR)':>12} | {'Tb (degF)':>12}")
        print("-" * 50)
        for comp in ["n-C10", "n-C15", "n-C20", "n-C25", "n-C30"]:
            props = await component_properties(client, comp)
            print(
                f"{comp:>12} | {props['molecular_weight_lb_lbmol']:8.2f} | "
                f"{props['critical_temperature_degR']:12.2f} | "
                f"{props['boiling_point_degR'] - RANKINE_OFFSET:12.2f}"
            )

        print("\n" + "=" * 80)
        print("Component Library Examples completed successfully!")
        print("=" * 80)


if __name__ == "__main__":
    asyncio.run(component_library_example())
