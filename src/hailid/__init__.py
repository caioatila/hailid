"""Leakage-safe pipeline for the satellite-based identification of hail-producing storms.

Implements the evaluation protocol of Sena et al. (Satellite-observed cloud-top and
lightning signatures of hail-producing storms over Brazil): hyperparameters fixed from
earlier Optuna studies, early stopping and threshold selection on the 2023 validation
year only, refit on 2021-2023, and a single evaluation on the 2024 test year.
"""

__version__ = "1.0.0"
