"""Data ingestion helper functions."""

import dagster as dg

from .config import experiment

experiment_partitions = dg.StaticPartitionsDefinition(list(experiment.keys()))

__all__ = ["experiment_partitions", "experiment"]
