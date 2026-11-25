# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Jacobian lens: fit and apply the average input-output Jacobian as a readout
of decoder-transformer residuals."""

from ._logging import configure_logging
from .fitting import fit, jacobian_for_prompt
from .hf import HFLensModel, Layout, from_hf
from .hooks import ActivationRecorder
from .lens import JacobianLens
from .protocol import LensModel

__all__ = [
    "ActivationRecorder",
    "HFLensModel",
    "JacobianLens",
    "Layout",
    "LensModel",
    "configure_logging",
    "fit",
    "from_hf",
    "jacobian_for_prompt",
]
