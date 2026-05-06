"""Experiment implementations."""

from cogbias_lab.experiments.anchoring import AnchoringExperiment
from cogbias_lab.experiments.availability import AvailabilityExperiment
from cogbias_lab.experiments.base import BaseExperiment, TrialResult
from cogbias_lab.experiments.conformity_asch import ConformityExperiment
from cogbias_lab.experiments.cross_bias import CrossBiasExperiment
from cogbias_lab.experiments.framing import FramingExperiment

__all__ = [
    "AnchoringExperiment",
    "AvailabilityExperiment",
    "BaseExperiment",
    "ConformityExperiment",
    "CrossBiasExperiment",
    "FramingExperiment",
    "TrialResult",
]
