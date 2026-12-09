"""Run the experiments: segmentation, lifetime value and cohorts on Online Retail II."""

import argparse
import logging

from customer_lab.config import load_config
from customer_lab.data import load_transactions
from customer_lab.runner import EXPERIMENTS, run_all

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--only", choices=EXPERIMENTS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = load_config(args.config)
    run_all(config, load_transactions(f"{config.data_dir}/raw"), args.only, args.force)
