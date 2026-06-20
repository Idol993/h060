import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os


def generate_test_data(output_file="test_data.csv", duration_hours=24, freq="5min"):
    start_time = datetime(2024, 1, 1, 0, 0, 0)
    periods = int(duration_hours * 60 / 5)
    times = [start_time + timedelta(minutes=5 * i) for i in range(periods)]

    np.random.seed(42)

    t = np.arange(periods)

    cpu_base = 30 + 10 * np.sin(2 * np.pi * t / (12 * 12))
    cpu = cpu_base + np.random.normal(0, 3, periods)

    qps_base = 1000 + 300 * np.sin(2 * np.pi * t / (12 * 12))
    qps = qps_base + np.random.normal(0, 50, periods)

    latency_base = 50 + 20 * np.sin(2 * np.pi * t / (12 * 12))
    latency = latency_base + np.random.normal(0, 5, periods)

    orders_base = 500 + 150 * np.sin(2 * np.pi * t / (12 * 12))
    orders = orders_base + np.random.normal(0, 30, periods)

    error_rate_base = 0.01 + 0.005 * np.sin(2 * np.pi * t / (12 * 12))
    error_rate = error_rate_base + np.random.normal(0, 0.002, periods)

    anomaly_idx = int(periods * 0.4)
    cpu[anomaly_idx:anomaly_idx + 12] += 40
    qps[anomaly_idx - 3:anomaly_idx + 9] += 800
    latency[anomaly_idx - 5:anomaly_idx + 15] += 80
    error_rate[anomaly_idx - 2:anomaly_idx + 10] += 0.05
    orders[anomaly_idx + 2:anomaly_idx + 14] -= 200

    anomaly_idx2 = int(periods * 0.75)
    cpu[anomaly_idx2:anomaly_idx2 + 8] -= 20
    qps[anomaly_idx2 - 2:anomaly_idx2 + 6] -= 400

    cpu = np.clip(cpu, 0, 100)
    qps = np.clip(qps, 0, None)
    latency = np.clip(latency, 0, None)
    orders = np.clip(orders, 0, None)
    error_rate = np.clip(error_rate, 0, 1)

    df = pd.DataFrame({
        "timestamp": times,
        "cpu_usage": cpu,
        "qps": qps,
        "response_time_ms": latency,
        "order_count": orders,
        "error_rate": error_rate,
    })

    output_path = os.path.join(os.path.dirname(__file__), output_file)
    df.to_csv(output_path, index=False)
    print(f"Test data generated: {output_path}")
    print(f"Rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print(f"Time range: {df['timestamp'].iloc[0]} ~ {df['timestamp'].iloc[-1]}")
    return output_path


if __name__ == "__main__":
    generate_test_data()
