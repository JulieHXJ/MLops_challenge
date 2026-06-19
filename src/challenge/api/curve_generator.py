from typing import Dict, List, Optional


DEFAULT_TEMPERATURE_GRID = [
    305.15,
    323.15,
    343.15,
    363.15,
    383.15,
    403.15,
    423.15,
    443.15,
    463.15,
    483.15,
    503.15,
    523.15,
    543.15,
    563.15,
]

DEFAULT_PRESSURE_GRID = [
    0.0,
    50.0,
    100.0,
    150.0,
    200.0,
]


def calculate_specific_volume(
    temperature: float,
    pressure: float,
    params: Dict[str, float],
) -> float:
    """
    Calculate one PVT point from predicted material parameters.

    Replace the formula below with the exact PVT/Tait equation used
    in your project.
    """

    # Example only.
    # You need to replace this with the real project formula.
    f004 = params["f004"]
    f009 = params["f009"]
    f021 = params["f021"]
    f031 = params["f031"]
    f038 = params["f038"]
    f044 = params["f044"]
    f056 = params["f056"]
    f068 = params["f068"]
    f081 = params["f081"]
    f085 = params["f085"]

    # Placeholder formula, not the real physical equation.
    specific_volume = (
        f004
        + f009 * temperature
        + f021 * pressure
        + f031 * temperature * pressure
        + f038
        + f044
        + f056
        + f068
        + f081
        + f085
    )

    return float(specific_volume)


def generate_pvt_curve(
    params: Dict[str, float],
    temperatures: Optional[List[float]] = None,
    pressures: Optional[List[float]] = None,
) -> List[Dict[str, float]]:
    """
    Generate PVT curve points from predicted target parameters.
    """

    temperatures = temperatures or DEFAULT_TEMPERATURE_GRID
    pressures = pressures or DEFAULT_PRESSURE_GRID

    curve = []

    for pressure in pressures:
        for temperature in temperatures:
            specific_volume = calculate_specific_volume(
                temperature=temperature,
                pressure=pressure,
                params=params,
            )

            curve.append(
                {
                    "temperature": float(temperature),
                    "pressure": float(pressure),
                    "specific_volume": specific_volume,
                }
            )

    return curve