"""The exception an edit raises on a damaged tree, carrying what its checks found."""

from typing import Iterable

import numpy as np

from ... import types
from .records import Finding, unmet


class DamagedHierarchy(AssertionError):
    """
    Raised when an edit meets a hierarchy that is inconsistent before the edit, with what
    the check met as `findings`, the new IDs the gate judged as `made`, every ID the
    raising run created as `created`, and the stored level 2 nodes it was replacing as
    `level2`.
    """

    def __init__(
        self, message: str, findings: Iterable[Finding] = (), made: Iterable[int] = ()
    ):
        super().__init__(message)
        self.findings: tuple[Finding, ...] = tuple(findings)
        self.made: frozenset[int] = frozenset(int(node) for node in made)
        # Every ID the raising run created, which its run records; `made` is the gate's.
        self.created: frozenset[int] = frozenset()
        self.level2: np.ndarray = types.empty_1d

    @classmethod
    def of(
        cls, what: str, found: Iterable[Finding], made: Iterable[int] = ()
    ) -> "DamagedHierarchy":
        """
        The failure saying `what`, ended by the sorted kind names of `found`, the
        findings it carries, with `made` as `__init__` takes it.
        """
        found = tuple(found)
        kinds = ", ".join(sorted({finding.kind.name for finding in found}))
        return cls(f"{what}: {kinds}", found, made)

    def stored_findings(self) -> tuple[Finding, ...]:
        """
        The findings holding a node other than the raising run's new IDs: those show
        stored damage, while the run's own nodes go with the run. All with none `made`.
        """
        if not self.made:
            return self.findings
        return tuple(unmet(self.findings, (), self.made))
