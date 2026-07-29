"""ADP feature-space backdoor optimization package."""

# Public API for the bilevel ADP Backdoor implementation. The implementation
# modules are mapped to the paper's Figure 2 terminology in their file headers.
from .config import ADPConfig
from .trigger import TriggerCandidate, apply_trigger
from .optimizer import ADPOptimizer, ADPResult

__all__ = [
    "ADPConfig",
    "ADPOptimizer",
    "ADPResult",
    "TriggerCandidate",
    "apply_trigger",
]
