"""Whole pipeline on invented toy transactions: no download, seconds."""

import logging

from customer_lab.config import load_config
from customer_lab.report import build_report
from customer_lab.runner import run_all
from customer_lab.toy import toy_transactions

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = load_config("configs/smoke.yaml")
    run_all(config, toy_transactions(700), force=True, small=True)
    build_report(config, readme=None)
    print("smoke run complete")
