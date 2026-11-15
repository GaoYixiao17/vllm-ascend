# SPDX-License-Identifier: Apache-2.0
"""Compatibility imports; model execution is shared by both URMA runtimes."""

from .model_storage import UrmaModelStorage as NativeUrmaStorage
from .model_storage import estimate_workspace_bytes

__all__ = ["NativeUrmaStorage", "estimate_workspace_bytes"]
