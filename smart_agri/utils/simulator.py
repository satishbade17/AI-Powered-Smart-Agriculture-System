"""Software replacement for IoT hardware: generates realistic sensor readings."""
import numpy as np
import pandas as pd


def simulate_sensors(hours: int = 48, seed: int | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = pd.date_range(end=pd.Timestamp.now().floor("h"), periods=hours, freq="h")
    hod = t.hour.values
    temp = 27 + 6 * np.sin((hod - 9) / 24 * 2 * np.pi) + rng.normal(0, .6, hours)
    hum = 65 - 18 * np.sin((hod - 9) / 24 * 2 * np.pi) + rng.normal(0, 2, hours)
    moisture = np.clip(55 - np.cumsum(rng.uniform(.1, .6, hours)) * .35 + rng.normal(0, 1, hours), 10, 90)
    # irrigation events refill moisture
    for i in range(24, hours, 24):
        moisture[i:] += 18
    moisture = np.clip(moisture, 10, 90)
    ph = 6.5 + rng.normal(0, .03, hours).cumsum() * .1
    light = np.clip(900 * np.sin((hod - 6) / 12 * np.pi), 0, None) + rng.normal(0, 20, hours).clip(0)
    return pd.DataFrame({"time": t, "temperature_c": temp.round(1), "humidity_pct": hum.round(1),
                         "soil_moisture_pct": moisture.round(1), "soil_ph": ph.round(2),
                         "light_wm2": light.round(0)})
