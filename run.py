import argparse
import json
import logging
import sys
import time

import numpy as np
import pandas as pd
import yaml


def write_error(output_file, version, message):
    metrics = {
        "version": version,
        "status": "error",
        "error_message": message
    }

    with open(output_file, "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


def load_config(config_path):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Invalid config structure")

    required = ["seed", "window", "version"]

    for key in required:
        if key not in config:
            raise ValueError(f"Missing config field: {key}")

    return config


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-file", required=True)

    args = parser.parse_args()

    logging.basicConfig(
        filename=args.log_file,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    start_time = time.time()

    try:

        logging.info("Job started")

        config = load_config(args.config)

        seed = config["seed"]
        window = config["window"]
        version = config["version"]

        np.random.seed(seed)

        logging.info(
            f"Config validated: seed={seed}, window={window}, version={version}"
        )

        try:
            df = pd.read_csv(args.input)
        except FileNotFoundError:
            raise ValueError("Input file not found")
        except Exception:
            raise ValueError("Invalid CSV format")

        if df.empty:
            raise ValueError("CSV file is empty")

        if "close" not in df.columns:
            raise ValueError("Missing required column: close")

        logging.info(f"Rows loaded: {len(df)}")

        logging.info("Computing rolling mean")

        df["rolling_mean"] = df["close"].rolling(window=window).mean()

        logging.info("Generating signals")

        valid_rows = df["rolling_mean"].notna()

        df["signal"] = 0

        df.loc[valid_rows, "signal"] = (
            df.loc[valid_rows, "close"]
            > df.loc[valid_rows, "rolling_mean"]
        ).astype(int)

        signal_rate = round(
            df.loc[valid_rows, "signal"].mean(),
            4
        )

        latency_ms = int(
            (time.time() - start_time) * 1000
        )

        metrics = {
            "version": version,
            "rows_processed": int(len(df)),
            "metric": "signal_rate",
            "value": float(signal_rate),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success"
        }

        with open(args.output, "w") as f:
            json.dump(metrics, f, indent=2)

        logging.info("Metrics generated")
        logging.info(metrics)
        logging.info("Job completed successfully")

        print(json.dumps(metrics, indent=2))

    except Exception as e:

        logging.exception(str(e))

        version = "v1"

        try:
            if "config" in locals():
                version = config.get("version", "v1")
        except:
            pass

        write_error(
            args.output,
            version,
            str(e)
        )

        sys.exit(1)


if __name__ == "__main__":
    main()