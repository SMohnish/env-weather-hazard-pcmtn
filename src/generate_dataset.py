"""Synthetic multi-hazard sensor + geography sequence generator."""

from pathlib import Path
import json
import numpy as np
import pandas as pd


# config
OUTPUT_DIR = "./data/sequences"

WINDOW_SIZE = 72
INTERVAL_MINUTES = 10

N_PER_HAZARD = 2500
N_NORMAL = 3000

RANDOM_SEED = 20260928

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15

HAZARD_NAMES = [
    "flood",
    "fire",
    "aqi",
    "heat",
    "landslide",
    "leak",
    "waterquality",
]

SENSOR_COLS = [
    "temp_c",
    "rh_pct",
    "rain_mm",
    "water_level_m",
    "soil_moisture_pct",
    "pm25_ug_m3",
    "pm10_ug_m3",
    "co_ppm",
    "no2_ppm",
    "so2_ppm",
    "wind_speed_ms",
    "vibration_rms_g",
]

GEO_COLS = [
    "slope_deg",
    "slope_aspect_sin",
    "slope_aspect_cos",
    "elevation_m",
    "catchment_area_ha",
    "soil_clay",
    "soil_loam",
    "soil_sandy",
    "soil_silt",
    "soil_peat",
    "veg_forest",
    "veg_shrub",
    "veg_agricultural",
    "veg_bare",
    "veg_urban",
    "terrain_concave",
    "terrain_convex",
    "terrain_planar",
]

C_SENSOR = len(SENSOR_COLS)
C_GEO = len(GEO_COLS)
SIDX = {name: i for i, name in enumerate(SENSOR_COLS)}
GIDX = {name: i for i, name in enumerate(GEO_COLS)}


# sensor bounds
CLIPS = {
    "temp_c": (-5.0, 55.0),
    "rh_pct": (0.0, 100.0),
    "rain_mm": (0.0, 50.0),
    "water_level_m": (0.0, 12.0),
    "soil_moisture_pct": (0.0, 100.0),
    "pm25_ug_m3": (0.0, 500.0),
    "pm10_ug_m3": (0.0, 600.0),
    "co_ppm": (0.0, 10.0),
    "no2_ppm": (0.0, 200.0),
    "so2_ppm": (0.0, 100.0),
    "wind_speed_ms": (0.0, 25.0),
    "vibration_rms_g": (0.001, 1.0),
}


# geography options
SOILS = ["clay", "loam", "sandy", "silt", "peat"]
VEGETATION = ["forest", "shrub", "agricultural", "bare", "urban"]
TERRAINS = ["concave", "convex", "planar"]


def sample_geography(rng):
    """Sample static geography independently of hazard."""

    slope = float(np.clip(rng.beta(1.8, 5.0) * 65.0, 0.0, 70.0))

    aspect = float(rng.uniform(0.0, 360.0))

    elevation = float(np.clip(
        rng.gamma(shape=2.2, scale=280.0), 0.0, 3000.0
    ))

    catchment = float(np.clip(
        rng.lognormal(mean=np.log(80.0), sigma=1.15),
        1.0,
        5000.0,
    ))

    soil = rng.choice(
        SOILS,
        p=[0.25, 0.30, 0.15, 0.20, 0.10],
    )

    vegetation = rng.choice(
        VEGETATION,
        p=[0.25, 0.15, 0.25, 0.10, 0.25],
    )

    terrain = rng.choice(
        TERRAINS,
        p=[0.38, 0.27, 0.35],
    )

    geo = np.zeros(C_GEO, dtype=np.float32)

    geo[GIDX["slope_deg"]] = slope
    geo[GIDX["slope_aspect_sin"]] = np.sin(np.deg2rad(aspect))
    geo[GIDX["slope_aspect_cos"]] = np.cos(np.deg2rad(aspect))
    geo[GIDX["elevation_m"]] = elevation
    geo[GIDX["catchment_area_ha"]] = catchment

    geo[GIDX[f"soil_{soil}"]] = 1.0
    geo[GIDX[f"veg_{vegetation}"]] = 1.0
    geo[GIDX[f"terrain_{terrain}"]] = 1.0

    return geo, {
        "slope_deg": slope,
        "elevation_m": elevation,
        "catchment_area_ha": catchment,
        "soil": soil,
        "vegetation": vegetation,
        "terrain": terrain,
    }


def ar1(T, mean, std, phi=0.90, rng=None):
    if rng is None:
        rng = np.random.default_rng()

    phi = float(np.clip(phi, 0.0, 0.999))
    innovation = std * np.sqrt(max(1e-8, 1.0 - phi ** 2))

    x = np.empty(T, dtype=np.float64)
    x[0] = mean + rng.normal(0.0, std)

    for t in range(1, T):
        x[t] = (
            mean
            + phi * (x[t - 1] - mean)
            + rng.normal(0.0, innovation)
        )

    return x


def smooth_noise(T, std, phi=0.95, rng=None):
    return ar1(T, 0.0, std, phi=phi, rng=rng)


def logistic_event(T, start, duration, amplitude, softness=0.12):
    """Smooth rise/fall envelope for hazard events."""
    t = np.arange(T, dtype=np.float64)

    duration = max(float(duration), 2.0)
    end = start + duration

    s = max(1.0, duration * softness)

    rise = 1.0 / (1.0 + np.exp(-(t - start) / s))
    fall = 1.0 / (1.0 + np.exp((t - end) / s))

    return amplitude * rise * fall


def choose_event_window(rng, T=WINDOW_SIZE):
    duration = int(rng.integers(12, 46))
    start = int(rng.integers(4, max(5, T - duration + 1)))
    return start, duration


def add_sensor_noise(seq, rng):
    """Add measurement noise and slow drift."""

    noise_fraction = {
        "temp_c": 0.12,
        "rh_pct": 0.9,
        "rain_mm": 0.08,
        "water_level_m": 0.025,
        "soil_moisture_pct": 0.8,
        "pm25_ug_m3": 0.035,
        "pm10_ug_m3": 0.035,
        "co_ppm": 0.035,
        "no2_ppm": 0.035,
        "so2_ppm": 0.035,
        "wind_speed_ms": 0.08,
        "vibration_rms_g": 0.06,
    }

    for name in SENSOR_COLS:
        i = SIDX[name]
        scale = max(
            float(np.std(seq[i])) * noise_fraction[name],
            1e-6,
        )

        seq[i] += rng.normal(0.0, scale, WINDOW_SIZE)

        drift = smooth_noise(
            WINDOW_SIZE,
            scale * 0.8,
            phi=0.98,
            rng=rng,
        )
        seq[i] += drift

    return seq


def apply_clips(seq):
    for name, (lo, hi) in CLIPS.items():
        seq[SIDX[name]] = np.clip(seq[SIDX[name]], lo, hi)

    return seq


def generate_background(geo_info, rng):
    """Generate baseline weather and pollutant series."""

    T = WINDOW_SIZE

    elevation = geo_info["elevation_m"]
    vegetation = geo_info["vegetation"]
    terrain = geo_info["terrain"]
    soil = geo_info["soil"]

    # lapse rate + weather noise
    base_temp = (
        29.0
        - 0.006 * elevation
        + rng.normal(0.0, 2.0)
    )

    # urban heat island offset
    if vegetation == "urban":
        base_temp += rng.uniform(0.5, 2.5)

    daily_slope = rng.uniform(-3.0, 4.0)

    temp = (
        base_temp
        + np.linspace(0.0, daily_slope, T)
        + ar1(T, 0.0, 1.2, phi=0.96, rng=rng)
    )

    # rh inversely tracks temp
    rh = (
        68.0
        - 0.65 * (temp - 25.0)
        + rng.normal(0.0, 3.0)
        + ar1(T, 0.0, 2.5, phi=0.94, rng=rng)
    )

    rain_probability = rng.uniform(0.05, 0.30)

    rain = np.zeros(T, dtype=np.float64)

    if rng.random() < rain_probability:
        start, duration = choose_event_window(rng, T)
        intensity = rng.uniform(0.5, 5.0)

        rain += logistic_event(
            T,
            start,
            duration,
            intensity,
            softness=0.15,
        )

        rain += np.maximum(
            0.0,
            rng.normal(0.0, 0.25, T),
        )

    # light background drizzle
    rain += rng.gamma(shape=0.25, scale=0.10, size=T)

    # water level follows catchment runoff
    catchment = geo_info["catchment_area_ha"]

    base_water = rng.uniform(0.6, 2.5)

    runoff_gain = (
        0.025
        * np.clip(np.sqrt(catchment / 50.0), 0.4, 8.0)
    )

    water = ar1(
        T,
        base_water,
        rng.uniform(0.10, 0.30),
        phi=0.97,
        rng=rng,
    )

    rain_memory = np.convolve(
        rain,
        np.exp(-np.arange(12) / 5.0),
        mode="full",
    )[:T]

    water += runoff_gain * rain_memory

    soil_capacity = {
        "clay": 0.95,
        "loam": 0.75,
        "sandy": 0.45,
        "silt": 0.80,
        "peat": 0.90,
    }[soil]

    soil_moisture = (
        rng.uniform(35.0, 65.0)
        + 3.5 * soil_capacity * np.cumsum(rain) / max(T, 1)
        + ar1(T, 0.0, 2.0, phi=0.96, rng=rng)
    )

    wind = np.maximum(
        0.0,
        ar1(
            T,
            rng.uniform(1.5, 5.0),
            rng.uniform(0.8, 1.8),
            phi=0.90,
            rng=rng,
        ),
    )

    # background air quality
    urban_factor = 1.0 if vegetation == "urban" else 0.55
    forest_factor = 0.85 if vegetation == "forest" else 1.0

    pm25 = np.maximum(
        0.0,
        ar1(
            T,
            rng.uniform(18, 55) * urban_factor,
            rng.uniform(6, 16),
            phi=0.92,
            rng=rng,
        ),
    )

    pm10 = np.maximum(
        pm25 * rng.uniform(1.35, 1.75)
        + ar1(T, 0.0, 4.0, phi=0.90, rng=rng),
        0.0,
    )

    no2 = np.maximum(
        0.0,
        ar1(
            T,
            rng.uniform(8, 35) * urban_factor,
            rng.uniform(4, 10),
            phi=0.91,
            rng=rng,
        ),
    )

    so2 = np.maximum(
        0.0,
        ar1(
            T,
            rng.uniform(2, 15) * urban_factor,
            rng.uniform(2, 5),
            phi=0.92,
            rng=rng,
        ),
    )

    co = np.maximum(
        0.02,
        ar1(
            T,
            rng.uniform(0.15, 0.55) * forest_factor,
            rng.uniform(0.05, 0.15),
            phi=0.92,
            rng=rng,
        ),
    )

    vibration = np.maximum(
        0.001,
        ar1(
            T,
            rng.uniform(0.015, 0.045),
            rng.uniform(0.005, 0.012),
            phi=0.90,
            rng=rng,
        ),
    )

    seq = np.zeros((C_SENSOR, T), dtype=np.float64)

    seq[SIDX["temp_c"]] = temp
    seq[SIDX["rh_pct"]] = rh
    seq[SIDX["rain_mm"]] = rain
    seq[SIDX["water_level_m"]] = water
    seq[SIDX["soil_moisture_pct"]] = soil_moisture
    seq[SIDX["pm25_ug_m3"]] = pm25
    seq[SIDX["pm10_ug_m3"]] = pm10
    seq[SIDX["co_ppm"]] = co
    seq[SIDX["no2_ppm"]] = no2
    seq[SIDX["so2_ppm"]] = so2
    seq[SIDX["wind_speed_ms"]] = wind
    seq[SIDX["vibration_rms_g"]] = vibration

    return seq


def apply_flood_process(seq, geo, severity, rng):
    """Simulate rain-driven runoff and water level rise."""

    T = WINDOW_SIZE

    start, duration = choose_event_window(rng, T)

    catchment_factor = np.clip(
        np.sqrt(geo["catchment_area_ha"] / 100.0),
        0.4,
        6.0,
    )

    terrain_factor = {
        "concave": 1.30,
        "planar": 1.00,
        "convex": 0.75,
    }[geo["terrain"]]

    rain_amp = (
        rng.uniform(2.0, 7.0)
        * (0.5 + severity)
    )

    rain_event = logistic_event(
        T,
        start,
        duration,
        rain_amp,
    )

    seq[SIDX["rain_mm"]] += rain_event

    delayed = np.convolve(
        rain_event,
        np.exp(-np.arange(16) / 5.0),
        mode="full",
    )[:T]

    water_gain = (
        rng.uniform(0.25, 0.75)
        * catchment_factor
        * terrain_factor
        * (0.4 + severity)
    )

    seq[SIDX["water_level_m"]] += water_gain * delayed

    seq[SIDX["soil_moisture_pct"]] += (
        2.0
        * delayed
        * rng.uniform(0.7, 1.3)
    )

    return {
        "severity": severity,
        "start": start,
        "duration": duration,
        "latent_intensity": float(
            0.45 * severity
            + 0.25 * np.max(rain_event) / 8.0
            + 0.30 * np.max(delayed) / 10.0
        ),
    }


def apply_fire_process(seq, geo, severity, rng):
    """Simulate fire heat, smoke, and CO rise."""

    T = WINDOW_SIZE

    start, duration = choose_event_window(rng, T)

    vegetation_factor = {
        "forest": 1.15,
        "shrub": 1.05,
        "agricultural": 0.90,
        "bare": 0.55,
        "urban": 0.70,
    }[geo["vegetation"]]

    dryness = np.clip(
        1.0 - seq[SIDX["rh_pct"]] / 100.0,
        0.0,
        1.0,
    )

    fire_envelope = logistic_event(
        T,
        start,
        duration,
        rng.uniform(0.45, 1.0) * severity,
    )

    thermal_gain = (
        rng.uniform(3.0, 12.0)
        * fire_envelope
        * vegetation_factor
    )

    smoke_gain = (
        rng.uniform(15.0, 110.0)
        * fire_envelope
        * vegetation_factor
    )

    co_gain = (
        rng.uniform(0.15, 1.5)
        * fire_envelope
    )

    seq[SIDX["temp_c"]] += thermal_gain
    seq[SIDX["pm25_ug_m3"]] += smoke_gain * (0.6 + 0.7 * dryness)
    seq[SIDX["pm10_ug_m3"]] += smoke_gain * rng.uniform(1.1, 1.8)
    seq[SIDX["co_ppm"]] += co_gain

    # mild wind coupling
    spread = (
        1.0
        + 0.02 * np.maximum(seq[SIDX["wind_speed_ms"]] - 4.0, 0.0)
    )

    seq[SIDX["pm25_ug_m3"]] *= (
        1.0 + 0.10 * fire_envelope * (spread - 1.0)
    )

    return {
        "severity": severity,
        "start": start,
        "duration": duration,
        "latent_intensity": float(
            0.35 * severity
            + 0.35 * np.max(fire_envelope)
            + 0.30 * np.mean(dryness)
        ),
    }


def apply_aqi_process(seq, geo, severity, rng):
    """Simulate particulate and gas pollution spike."""

    T = WINDOW_SIZE

    start, duration = choose_event_window(rng, T)

    event = logistic_event(
        T,
        start,
        duration,
        rng.uniform(0.35, 1.0) * severity,
    )

    industrial = (
        1.15 if geo["vegetation"] == "urban" else 0.85
    )

    pm_gain = rng.uniform(25.0, 130.0) * industrial
    no2_gain = rng.uniform(10.0, 70.0) * industrial
    so2_gain = rng.uniform(3.0, 35.0) * industrial

    seq[SIDX["pm25_ug_m3"]] += pm_gain * event
    seq[SIDX["pm10_ug_m3"]] += (
        pm_gain * rng.uniform(1.25, 1.8) * event
    )
    seq[SIDX["no2_ppm"]] += no2_gain * event
    seq[SIDX["so2_ppm"]] += so2_gain * event

    # optional stagnation
    if rng.random() < 0.65:
        seq[SIDX["wind_speed_ms"]] *= (
            1.0 - 0.25 * event
        )

    return {
        "severity": severity,
        "start": start,
        "duration": duration,
        "latent_intensity": float(
            0.45 * severity
            + 0.55 * np.max(event)
        ),
    }


def apply_heat_process(seq, geo, severity, rng):
    """Simulate heatwave temp rise and rh drop."""

    T = WINDOW_SIZE

    start, duration = choose_event_window(rng, T)

    event = logistic_event(
        T,
        start,
        duration,
        rng.uniform(0.35, 1.0) * severity,
    )

    urban_factor = (
        1.25 if geo["vegetation"] == "urban" else 1.0
    )

    temp_gain = rng.uniform(3.0, 12.0) * urban_factor

    seq[SIDX["temp_c"]] += temp_gain * event

    seq[SIDX["rh_pct"]] -= (
        rng.uniform(4.0, 20.0)
        * event
    )

    if rng.random() < 0.55:
        seq[SIDX["wind_speed_ms"]] *= (
            1.0 - 0.12 * event
        )

    return {
        "severity": severity,
        "start": start,
        "duration": duration,
        "latent_intensity": float(
            0.65 * severity
            + 0.35 * np.max(event)
        ),
    }


def apply_landslide_process(seq, geo, severity, rng):
    """Simulate rain infiltration, soil saturation, and slope vibration."""

    T = WINDOW_SIZE

    start, duration = choose_event_window(rng, T)

    slope_factor = np.clip(
        geo["slope_deg"] / 35.0,
        0.25,
        2.0,
    )

    soil_factor = {
        "clay": 1.25,
        "peat": 1.15,
        "silt": 1.05,
        "loam": 0.95,
        "sandy": 0.75,
    }[geo["soil"]]

    rain_event = logistic_event(
        T,
        start,
        duration,
        rng.uniform(1.0, 6.0) * severity,
    )

    seq[SIDX["rain_mm"]] += rain_event

    moisture_gain = (
        rng.uniform(4.0, 15.0)
        * rain_event
        * soil_factor
    )

    seq[SIDX["soil_moisture_pct"]] += moisture_gain

    vibration_event = logistic_event(
        T,
        start + int(rng.integers(0, 5)),
        max(8, duration // 2),
        rng.uniform(0.01, 0.16)
        * (0.4 + severity)
        * (0.4 + slope_factor),
    )

    seq[SIDX["vibration_rms_g"]] += vibration_event

    delayed_rain = np.convolve(
        rain_event,
        np.exp(-np.arange(12) / 4.0),
        mode="full",
    )[:T]

    slope_stress = (
        slope_factor
        * soil_factor
        * np.max(delayed_rain) / 8.0
    )

    return {
        "severity": severity,
        "start": start,
        "duration": duration,
        "latent_intensity": float(
            0.30 * severity
            + 0.30 * slope_factor
            + 0.25 * np.clip(
                np.mean(seq[SIDX["soil_moisture_pct"]]) / 100.0,
                0.0,
                1.0,
            )
            + 0.15 * slope_stress
        ),
    }


def apply_leak_process(seq, geo, severity, rng):
    """Simulate gas leak (CO, NO2, SO2)."""

    T = WINDOW_SIZE

    start, duration = choose_event_window(rng, T)

    event = logistic_event(
        T,
        start,
        duration,
        rng.uniform(0.35, 1.0) * severity,
    )

    ventilation_factor = {
        "urban": 1.0,
        "bare": 0.90,
        "shrub": 0.85,
        "agricultural": 0.80,
        "forest": 0.70,
    }[geo["vegetation"]]

    concentration = (
        event * ventilation_factor
    )

    seq[SIDX["co_ppm"]] += (
        rng.uniform(0.25, 2.2)
        * concentration
    )

    seq[SIDX["no2_ppm"]] += (
        rng.uniform(8.0, 65.0)
        * concentration
    )

    seq[SIDX["so2_ppm"]] += (
        rng.uniform(3.0, 45.0)
        * concentration
    )

    # optional particulate co-emission
    if rng.random() < 0.65:
        seq[SIDX["pm25_ug_m3"]] += (
            rng.uniform(10.0, 90.0)
            * concentration
        )

    return {
        "severity": severity,
        "start": start,
        "duration": duration,
        "latent_intensity": float(
            0.50 * severity
            + 0.50 * np.max(concentration)
        ),
    }


def apply_waterquality_process(seq, geo, severity, rng):
    """Simulate runoff turbidity/temp proxy for water quality."""

    T = WINDOW_SIZE

    start, duration = choose_event_window(rng, T)

    runoff = logistic_event(
        T,
        start,
        duration,
        rng.uniform(0.3, 1.0) * severity,
    )

    catchment_factor = np.clip(
        np.sqrt(geo["catchment_area_ha"] / 100.0),
        0.5,
        5.0,
    )

    agricultural_factor = (
        1.25 if geo["vegetation"] == "agricultural"
        else 0.85
    )

    seq[SIDX["rain_mm"]] += (
        rng.uniform(1.0, 5.0)
        * runoff
    )

    seq[SIDX["water_level_m"]] += (
        rng.uniform(0.15, 0.60)
        * catchment_factor
        * runoff
    )

    # pm10 as turbidity proxy
    seq[SIDX["pm10_ug_m3"]] += (
        rng.uniform(15.0, 90.0)
        * agricultural_factor
        * runoff
    )

    seq[SIDX["temp_c"]] += (
        rng.uniform(0.5, 4.0)
        * runoff
    )

    return {
        "severity": severity,
        "start": start,
        "duration": duration,
        "latent_intensity": float(
            0.45 * severity
            + 0.30 * np.max(runoff)
            + 0.25 * np.clip(
                geo["catchment_area_ha"] / 1000.0,
                0.0,
                1.0,
            )
        ),
    }


# per-hazard label thresholds
LABEL_THRESHOLDS = {
    "flood": 0.75,
    "fire": 0.20,
    "aqi": 0.32,
    "heat": 0.20,
    "landslide": 0.50,
    "leak": 0.32,
    "waterquality": 0.30,
}


def calibrate_latent_intensity(name, event, seq, geo):
    """Compute final hazard score from event + sensor/geo state."""

    if event is None:
        return 0.0

    severity = event["severity"]
    base = event["latent_intensity"]

    if name == "flood":
        rain = np.percentile(seq[SIDX["rain_mm"]], 90) / 12.0
        water = np.percentile(seq[SIDX["water_level_m"]], 90) / 6.0
        catchment = np.clip(
            np.sqrt(geo["catchment_area_ha"] / 100.0) / 3.0,
            0.0,
            1.0,
        )

        return float(
            0.30 * base
            + 0.20 * severity
            + 0.25 * np.clip(rain, 0, 1)
            + 0.20 * np.clip(water, 0, 1)
            + 0.05 * catchment
        )

    if name == "fire":
        temp = np.percentile(seq[SIDX["temp_c"]], 90)
        rh = np.percentile(seq[SIDX["rh_pct"]], 20)
        pm = np.percentile(seq[SIDX["pm25_ug_m3"]], 90)
        co = np.percentile(seq[SIDX["co_ppm"]], 90)

        thermal = np.clip((temp - 32.0) / 15.0, 0, 1)
        dry = np.clip((65.0 - rh) / 55.0, 0, 1)
        smoke = np.clip(pm / 180.0, 0, 1)
        carbon = np.clip(co / 2.5, 0, 1)

        return float(
            0.20 * base
            + 0.15 * severity
            + 0.25 * thermal
            + 0.20 * dry
            + 0.15 * smoke
            + 0.05 * carbon
        )

    if name == "aqi":
        pm = np.percentile(seq[SIDX["pm25_ug_m3"]], 90)
        no2 = np.percentile(seq[SIDX["no2_ppm"]], 90)
        so2 = np.percentile(seq[SIDX["so2_ppm"]], 90)

        pm_score = np.clip(pm / 180.0, 0, 1)
        no2_score = np.clip(no2 / 100.0, 0, 1)
        so2_score = np.clip(so2 / 50.0, 0, 1)

        return float(
            0.25 * base
            + 0.15 * severity
            + 0.40 * pm_score
            + 0.12 * no2_score
            + 0.08 * so2_score
        )

    if name == "heat":
        temp = np.percentile(seq[SIDX["temp_c"]], 90)
        rh = np.percentile(seq[SIDX["rh_pct"]], 20)

        thermal = np.clip((temp - 34.0) / 14.0, 0, 1)
        humidity = np.clip((60.0 - rh) / 55.0, 0, 1)

        return float(
            0.25 * base
            + 0.15 * severity
            + 0.45 * thermal
            + 0.15 * humidity
        )

    if name == "landslide":
        slope = np.clip(geo["slope_deg"] / 45.0, 0, 1)
        moisture = np.percentile(
            seq[SIDX["soil_moisture_pct"]], 90
        ) / 100.0
        rain = np.percentile(
            seq[SIDX["rain_mm"]], 90
        ) / 10.0
        vibration = np.percentile(
            seq[SIDX["vibration_rms_g"]], 90
        ) / 0.20

        soil_factor = {
            "clay": 1.0,
            "peat": 0.90,
            "silt": 0.75,
            "loam": 0.65,
            "sandy": 0.45,
        }[geo["soil"]]

        return float(
            0.15 * base
            + 0.10 * severity
            + 0.25 * slope
            + 0.25 * np.clip(moisture, 0, 1)
            + 0.15 * np.clip(rain, 0, 1)
            + 0.10 * np.clip(vibration, 0, 1)
        ) * (0.70 + 0.30 * soil_factor)

    if name == "leak":
        co = np.percentile(seq[SIDX["co_ppm"]], 90)
        no2 = np.percentile(seq[SIDX["no2_ppm"]], 90)
        so2 = np.percentile(seq[SIDX["so2_ppm"]], 90)

        co_score = np.clip(co / 2.5, 0, 1)
        no2_score = np.clip(no2 / 100.0, 0, 1)
        so2_score = np.clip(so2 / 50.0, 0, 1)

        return float(
            0.25 * base
            + 0.15 * severity
            + 0.25 * co_score
            + 0.20 * no2_score
            + 0.15 * so2_score
        )

    if name == "waterquality":
        rain = np.percentile(
            seq[SIDX["rain_mm"]], 90
        ) / 10.0

        water = np.percentile(
            seq[SIDX["water_level_m"]], 90
        ) / 6.0

        pm10 = np.percentile(
            seq[SIDX["pm10_ug_m3"]], 90
        ) / 250.0

        return float(
            0.25 * base
            + 0.15 * severity
            + 0.25 * np.clip(rain, 0, 1)
            + 0.20 * np.clip(water, 0, 1)
            + 0.15 * np.clip(pm10, 0, 1)
        )

    return 0.0


PROCESS_FUNCTIONS = {
    "flood": apply_flood_process,
    "fire": apply_fire_process,
    "aqi": apply_aqi_process,
    "heat": apply_heat_process,
    "landslide": apply_landslide_process,
    "leak": apply_leak_process,
    "waterquality": apply_waterquality_process,
}


def generate_sequence(requested_hazard, rng):
    """Generate one sensor + geo sequence and its multi-label targets."""

    geo, geo_info = sample_geography(rng)
    seq = generate_background(geo_info, rng)

    events = {}

    if requested_hazard is not None:
        severity = float(
            rng.beta(2.0, 2.0)
        )

        # bias toward near-threshold cases
        severity = 0.25 + 0.75 * severity

        event = PROCESS_FUNCTIONS[requested_hazard](
            seq,
            geo_info,
            severity,
            rng,
        )

        events[requested_hazard] = event

    # add occasional weak confounder
    if rng.random() < 0.28:
        candidates = [
            h for h in HAZARD_NAMES
            if h != requested_hazard
        ]

        confounder = rng.choice(candidates)

        severity = float(rng.uniform(0.10, 0.45))

        event = PROCESS_FUNCTIONS[confounder](
            seq,
            geo_info,
            severity,
            rng,
        )

        events[confounder] = event

    # occasional compound hazard
    if rng.random() < 0.12:
        candidates = [
            h for h in HAZARD_NAMES
            if h != requested_hazard and h not in events
        ]

        if candidates:
            compound = rng.choice(candidates)
            severity = float(rng.uniform(0.20, 0.60))

            event = PROCESS_FUNCTIONS[compound](
                seq,
                geo_info,
                severity,
                rng,
            )

            events[compound] = event

    seq = add_sensor_noise(seq, rng)
    seq = apply_clips(seq)

    latent_scores = {
        hazard: 0.0
        for hazard in HAZARD_NAMES
    }

    for hazard in HAZARD_NAMES:
        event = events.get(hazard)

        if event is not None:
            latent_scores[hazard] = calibrate_latent_intensity(
                hazard,
                event,
                seq,
                geo_info,
            )
        else:
            latent_scores[hazard] = background_risk(
                hazard,
                seq,
                geo_info,
                rng,
            )

    labels = np.array(
        [
            1.0
            if latent_scores[h] >= LABEL_THRESHOLDS[h]
            else 0.0
            for h in HAZARD_NAMES
        ],
        dtype=np.float32,
    )

    return (
        seq.astype(np.float32),
        geo.astype(np.float32),
        labels,
        latent_scores,
        geo_info,
        events,
    )


def background_risk(hazard, seq, geo, rng):
    """Baseline hazard risk when no event was injected."""

    if hazard == "flood":
        rain = np.percentile(seq[SIDX["rain_mm"]], 90) / 8.0
        water = np.percentile(seq[SIDX["water_level_m"]], 90) / 5.0
        catchment = np.clip(
            np.sqrt(geo["catchment_area_ha"] / 100.0) / 3.0,
            0,
            1,
        )
        return float(
            0.40 * np.clip(rain, 0, 1)
            + 0.35 * np.clip(water, 0, 1)
            + 0.25 * catchment
        )

    if hazard == "fire":
        temp = np.percentile(seq[SIDX["temp_c"]], 90)
        rh = np.percentile(seq[SIDX["rh_pct"]], 20)
        pm = np.percentile(seq[SIDX["pm25_ug_m3"]], 90)

        return float(
            0.45 * np.clip((temp - 32) / 16, 0, 1)
            + 0.35 * np.clip((60 - rh) / 55, 0, 1)
            + 0.20 * np.clip(pm / 180, 0, 1)
        )

    if hazard == "aqi":
        pm = np.percentile(seq[SIDX["pm25_ug_m3"]], 90)
        no2 = np.percentile(seq[SIDX["no2_ppm"]], 90)

        return float(
            0.70 * np.clip(pm / 180, 0, 1)
            + 0.30 * np.clip(no2 / 100, 0, 1)
        )

    if hazard == "heat":
        temp = np.percentile(seq[SIDX["temp_c"]], 90)
        rh = np.percentile(seq[SIDX["rh_pct"]], 20)

        return float(
            0.70 * np.clip((temp - 34) / 14, 0, 1)
            + 0.30 * np.clip((60 - rh) / 55, 0, 1)
        )

    if hazard == "landslide":
        slope = np.clip(geo["slope_deg"] / 45, 0, 1)
        moisture = np.percentile(
            seq[SIDX["soil_moisture_pct"]], 90
        ) / 100.0
        rain = np.percentile(
            seq[SIDX["rain_mm"]], 90
        ) / 10.0

        return float(
            0.35 * slope
            + 0.40 * np.clip(moisture, 0, 1)
            + 0.25 * np.clip(rain, 0, 1)
        )

    if hazard == "leak":
        co = np.percentile(seq[SIDX["co_ppm"]], 90)
        no2 = np.percentile(seq[SIDX["no2_ppm"]], 90)
        so2 = np.percentile(seq[SIDX["so2_ppm"]], 90)

        return float(
            0.30 * np.clip(co / 2.5, 0, 1)
            + 0.35 * np.clip(no2 / 100, 0, 1)
            + 0.35 * np.clip(so2 / 50, 0, 1)
        )

    if hazard == "waterquality":
        rain = np.percentile(seq[SIDX["rain_mm"]], 90) / 10
        water = np.percentile(seq[SIDX["water_level_m"]], 90) / 6
        pm10 = np.percentile(seq[SIDX["pm10_ug_m3"]], 90) / 250

        return float(
            0.40 * np.clip(rain, 0, 1)
            + 0.30 * np.clip(water, 0, 1)
            + 0.30 * np.clip(pm10, 0, 1)
        )

    return 0.0


def make_metadata(
    sample_id,
    requested_hazard,
    labels,
    latent_scores,
    geo_info,
    events,
):
    row = {
        "sample_id": sample_id,
        "requested_hazard": (
            requested_hazard
            if requested_hazard is not None
            else "hard_negative"
        ),
        "slope_deg": geo_info["slope_deg"],
        "elevation_m": geo_info["elevation_m"],
        "catchment_area_ha": geo_info["catchment_area_ha"],
        "soil": geo_info["soil"],
        "vegetation": geo_info["vegetation"],
        "terrain": geo_info["terrain"],
    }

    for i, hazard in enumerate(HAZARD_NAMES):
        row[f"label_{hazard}"] = int(labels[i])
        row[f"risk_{hazard}"] = float(latent_scores[hazard])

        event = events.get(hazard)

        if event is None:
            row[f"event_{hazard}"] = 0
            row[f"severity_{hazard}"] = 0.0
            row[f"start_{hazard}"] = -1
            row[f"duration_{hazard}"] = 0
        else:
            row[f"event_{hazard}"] = 1
            row[f"severity_{hazard}"] = float(event["severity"])
            row[f"start_{hazard}"] = int(event["start"])
            row[f"duration_{hazard}"] = int(event["duration"])

    return row


def assign_node_groups(n, rng):
    """Split deployment nodes before train/val/test assignment."""

    node_ids = np.arange(n)

    rng.shuffle(node_ids)

    n_train = int(n * TRAIN_FRAC)
    n_val = int(n * VAL_FRAC)

    split = np.full(n, "test", dtype=object)

    split[node_ids[:n_train]] = "train"
    split[node_ids[n_train:n_train + n_val]] = "val"

    return split


def save_scalers(out, X_train, G_train):
    sensor_mean = X_train.mean(axis=(0, 2))
    sensor_std = X_train.std(axis=(0, 2)).clip(min=1e-6)

    pd.DataFrame({
        "feature": SENSOR_COLS,
        "mean": sensor_mean,
        "std": sensor_std,
    }).to_csv(
        out / "sensor_scaler.csv",
        index=False,
    )

    continuous_geo = [
        "slope_deg",
        "elevation_m",
        "catchment_area_ha",
    ]

    indices = [
        GIDX[x]
        for x in continuous_geo
    ]

    geo_mean = G_train[:, indices].mean(axis=0)
    geo_std = G_train[:, indices].std(axis=0).clip(min=1e-6)

    pd.DataFrame({
        "feature": continuous_geo,
        "mean": geo_mean,
        "std": geo_std,
    }).to_csv(
        out / "geo_scaler.csv",
        index=False,
    )


def run():
    print("=" * 72)
    print("Environmental Hazard Dataset Generator")
    print("=" * 72)

    print(f"Window             : {WINDOW_SIZE} steps")
    print(f"Interval           : {INTERVAL_MINUTES} minutes")
    print(f"Window duration    : {WINDOW_SIZE * INTERVAL_MINUTES / 60:.1f} hours")
    print(f"Sensor channels    : {C_SENSOR}")
    print(f"Geography features : {C_GEO}")
    print(f"Hazards            : {len(HAZARD_NAMES)}")
    print()

    rng = np.random.default_rng(RANDOM_SEED)

    X_list = []
    G_list = []
    y_list = []
    metadata = []

    sample_id = 0

    # single-hazard samples
    for hazard in HAZARD_NAMES:

        print(
            f"Generating {N_PER_HAZARD:,} "
            f"{hazard} candidate sequences..."
        )

        for _ in range(N_PER_HAZARD):

            (
                seq,
                geo,
                labels,
                latent_scores,
                geo_info,
                events,
            ) = generate_sequence(
                hazard,
                rng,
            )

            X_list.append(seq)
            G_list.append(geo)
            y_list.append(labels)

            metadata.append(
                make_metadata(
                    sample_id,
                    hazard,
                    labels,
                    latent_scores,
                    geo_info,
                    events,
                )
            )

            sample_id += 1

    # normal / hard-negative samples
    print(
        f"Generating {N_NORMAL:,} normal/hard-negative sequences..."
    )

    for _ in range(N_NORMAL):

        (
            seq,
            geo,
            labels,
            latent_scores,
            geo_info,
            events,
        ) = generate_sequence(
            None,
            rng,
        )

        X_list.append(seq)
        G_list.append(geo)
        y_list.append(labels)

        metadata.append(
            make_metadata(
                sample_id,
                None,
                labels,
                latent_scores,
                geo_info,
                events,
            )
        )

        sample_id += 1

    X = np.asarray(X_list, dtype=np.float32)
    G = np.asarray(G_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.float32)

    print()
    print("Generated arrays:")
    print(f"X : {X.shape}")
    print(f"G : {G.shape}")
    print(f"y : {y.shape}")

    # split by node
    split = assign_node_groups(
        len(X),
        rng,
    )

    train_idx = np.where(split == "train")[0]
    val_idx = np.where(split == "val")[0]
    test_idx = np.where(split == "test")[0]

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    splits = {
        "train": (
            X[train_idx],
            G[train_idx],
            y[train_idx],
        ),
        "val": (
            X[val_idx],
            G[val_idx],
            y[val_idx],
        ),
        "test": (
            X[test_idx],
            G[test_idx],
            y[test_idx],
        ),
    }

    print()
    print(
        f"Split: "
        f"train={len(train_idx):,}, "
        f"val={len(val_idx):,}, "
        f"test={len(test_idx):,}"
    )

    out = Path(OUTPUT_DIR)
    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    for split_name, (
        Xs,
        Gs,
        ys,
    ) in splits.items():

        np.save(
            out / f"X_{split_name}.npy",
            Xs,
        )

        np.save(
            out / f"geo_{split_name}.npy",
            Gs,
        )

        np.save(
            out / f"y_{split_name}.npy",
            ys,
        )

    y_train = splits["train"][2]

    print()
    print("Training class balance:")
    print("-" * 55)

    class_weights = []

    for i, hazard in enumerate(HAZARD_NAMES):

        positive = int(y_train[:, i].sum())
        total = len(y_train)

        negative = total - positive

        weight = (
            negative / positive
            if positive > 0
            else 1.0
        )

        class_weights.append(
            float(weight)
        )

        print(
            f"{hazard:<15} "
            f"{positive:>6}/{total:<6} "
            f"({100.0 * positive / total:5.2f}%)"
        )

    pd.DataFrame({
        "hazard": HAZARD_NAMES,
        "weight": class_weights,
    }).to_csv(
        out / "class_weights.csv",
        index=False,
    )

    # verify all splits have both classes
    for split_name, (_, _, ys) in splits.items():
        for i, hazard in enumerate(HAZARD_NAMES):
            positives = int(ys[:, i].sum())
            negatives = int(len(ys) - positives)
            if positives == 0 or negatives == 0:
                raise RuntimeError(
                    f"Invalid {split_name} split for {hazard}: "
                    f"positives={positives}, negatives={negatives}. "
                    "Dataset generation must be fixed before training."
                )

    save_scalers(
        out,
        splits["train"][0],
        splits["train"][1],
    )

    metadata_df = pd.DataFrame(metadata)

    first = ["sample_id", "requested_hazard"]
    remaining = [
        c for c in metadata_df.columns
        if c not in first
    ]

    metadata_df = metadata_df[
        first + remaining
    ]

    metadata_df.to_csv(
        out / "sample_metadata.csv",
        index=False,
    )

    meta = {
        "generator": "generate_dataset.py",
        "generator_version": "3.0-improved-overlap",
        "synthetic_data": True,
        "random_seed": RANDOM_SEED,
        "n_samples": int(len(X)),
        "n_sensor_channels": C_SENSOR,
        "n_geo_features": C_GEO,
        "window_size": WINDOW_SIZE,
        "interval_minutes": INTERVAL_MINUTES,
        "window_hours": WINDOW_SIZE * INTERVAL_MINUTES / 60.0,
        "n_hazards": len(HAZARD_NAMES),
        "sensor_cols": SENSOR_COLS,
        "geo_cols": GEO_COLS,
        "hazard_names": HAZARD_NAMES,
        "label_thresholds": LABEL_THRESHOLDS,
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "test_size": len(test_idx),
        "design_notes": [
            "Geography is sampled independently of the requested hazard.",
            "Normal and hazard sequences share environmental distributions.",
            "Hard negatives and near-threshold cases are included.",
            "Hazard onset and duration are randomized.",
            "Sensor noise and temporal drift are included.",
            "Weak confounders and compound events are included.",
            "Train/validation/test samples are independently generated.",
            "Waterquality is a proxy label because direct water-quality sensors are absent.",
        ],
    }

    with open(
        out / "meta.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            meta,
            f,
            indent=2,
        )

    print()
    print("=" * 72)
    print("FINAL DATASET")
    print("=" * 72)

    for split_name in ["train", "val", "test"]:

        Xs, Gs, ys = splits[split_name]

        print()
        print(
            f"{split_name.upper()}: "
            f"X={Xs.shape}, "
            f"G={Gs.shape}, "
            f"y={ys.shape}"
        )

        for i, hazard in enumerate(HAZARD_NAMES):

            rate = float(
                ys[:, i].mean()
            )

            print(
                f"  {hazard:<15}: "
                f"{rate * 100:6.2f}% positive"
            )

    print()
    print(f"Saved dataset to: {out.resolve()}")
    print()
    print("Files:")
    print("  X_train.npy")
    print("  X_val.npy")
    print("  X_test.npy")
    print("  geo_train.npy")
    print("  geo_val.npy")
    print("  geo_test.npy")
    print("  y_train.npy")
    print("  y_val.npy")
    print("  y_test.npy")
    print("  sensor_scaler.csv")
    print("  geo_scaler.csv")
    print("  class_weights.csv")
    print("  sample_metadata.csv")
    print("  meta.json")
    print()
    print("Done.")


if __name__ == "__main__":
    run()
