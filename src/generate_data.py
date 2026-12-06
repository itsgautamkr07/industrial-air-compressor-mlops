# src/generate_data.py
import os
import numpy as np
import pandas as pd


def generate_dataset(n_records: int, seed: int, version: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Normalized draws U(0,1)
    a_norm = rng.uniform(0, 1, n_records)
    b_norm = rng.uniform(0, 1, n_records)
    c_norm = rng.uniform(0, 1, n_records)
    d_norm = rng.uniform(0, 1, n_records)
    e_norm = rng.uniform(0, 1, n_records)
    f_norm = rng.uniform(0, 1, n_records)
    g_norm = rng.uniform(0, 1, n_records)
    h_norm = rng.binomial(1, 0.5, n_records).astype(float)

    # V2 shifted conditions
    if version == "V2":
        b_norm = rng.uniform(0.25, 1.0, n_records)
        d_norm = rng.uniform(0.25, 1.0, n_records)
        e_norm = rng.uniform(0.25, 1.0, n_records)
        g_norm = rng.uniform(0.0, 0.75, n_records)

    # Map to physical ranges
    discharge_pressure = np.round(5.0 + a_norm * (12.0 - 5.0), 3)
    motor_temperature = np.round(45.0 + b_norm * (105.0 - 45.0), 3)
    vibration = np.round(1.0 + c_norm * (12.0 - 1.0), 3)
    duty_cycle = np.round(20.0 + d_norm * (100.0 - 20.0), 3)
    days_since_service = np.rint(0.0 + e_norm * 180.0).astype(int)
    filter_pressure_drop = np.round(0.1 + f_norm * (2.0 - 0.1), 3)
    cooling_airflow = np.round(40.0 + g_norm * (100.0 - 40.0), 3)
    standby_compressor = h_norm.astype(int)

    # Recompute normalized values after rounding integer counts
    a = (discharge_pressure - 5.0) / (12.0 - 5.0)
    b = (motor_temperature - 45.0) / (105.0 - 45.0)
    c = (vibration - 1.0) / (12.0 - 1.0)
    d = (duty_cycle - 20.0) / (100.0 - 20.0)
    e = days_since_service / 180.0
    f = (filter_pressure_drop - 0.1) / (2.0 - 0.1)
    g = (cooling_airflow - 40.0) / (100.0 - 40.0)
    h = standby_compressor.astype(float)

    risk_score = (
        0.11 * a
        + 0.16 * b
        + 0.16 * c
        + 0.12 * d
        + 0.10 * e
        + 0.10 * f
        + 0.12 * (1.0 - g)
        + 0.04 * (1.0 - h)
        + 0.17 * b * d
    )
    noise = rng.normal(0.0, 0.09, n_records)
    unscheduled_stop = ((risk_score + noise) >= 0.55).astype(int)

    prefix = "COMP_V1_" if version == "V1" else "COMP_V2_"
    record_ids = [f"{prefix}{i:04d}" for i in range(1, n_records + 1)]

    return pd.DataFrame(
        {
            "record_id": record_ids,
            "discharge_pressure": discharge_pressure,
            "motor_temperature": motor_temperature,
            "vibration": vibration,
            "duty_cycle": duty_cycle,
            "days_since_service": days_since_service,
            "filter_pressure_drop": filter_pressure_drop,
            "cooling_airflow": cooling_airflow,
            "standby_compressor": standby_compressor,
            "unscheduled_stop": unscheduled_stop,
        }
    )


def main():
    os.makedirs("data/raw", exist_ok=True)
    v1 = generate_dataset(800, seed=42, version="V1")
    v2 = generate_dataset(400, seed=43, version="V2")

    v1.to_csv("data/raw/V1.csv", index=False)
    v2.to_csv("data/raw/V2.csv", index=False)

    print("V1 dataset created: data/raw/V1.csv | Rows:", len(v1))
    print(v1["unscheduled_stop"].value_counts())
    print("\nV2 dataset created: data/raw/V2.csv | Rows:", len(v2))
    print(v2["unscheduled_stop"].value_counts())


if __name__ == "__main__":
    main()