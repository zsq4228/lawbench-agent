"""Instance fingerprinting for reproducibility and tracking.

Each generated instance gets a unique fingerprint derived from its
template ID, seed, and parameter values. This allows:
- Exact reproduction of any instance given the same inputs
- Tracking which instances were evaluated
- Detecting if two runs used the same instances
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


class InstanceFingerprint:
    """Compute and verify instance fingerprints."""

    @staticmethod
    def compute(template_id: str, seed: int, params: dict[str, Any]) -> str:
        """Compute a deterministic fingerprint for an instance.

        The fingerprint is a SHA-256 hex digest of the canonicalized
        (template_id, seed, params) tuple. It is deterministic: the
        same inputs always produce the same fingerprint.
        """
        canonical = json.dumps(
            {"template_id": template_id, "seed": seed, "params": params},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def verify(
        fingerprint: str, template_id: str, seed: int, params: dict[str, Any]
    ) -> bool:
        """Verify that a fingerprint matches the given inputs."""
        expected = InstanceFingerprint.compute(template_id, seed, params)
        return fingerprint == expected
