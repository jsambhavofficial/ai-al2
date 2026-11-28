"""MiniCheck grounding scorer (Tang, Laban & Durrett, EMNLP 2024) -- OPTIONAL, needs the `minicheck` package + weights.

MiniCheck estimates whether a claim is *grounded* in a document: P(supported). It does not model REFUTES, so the engine
uses it only to adjust the SUPPORTS probability (see ImprovedEngine._doc_probs, `minicheck_weight`).

Install (from the authors' repository):  pip install "minicheck @ git+https://github.com/Liyan06/MiniCheck.git@main"
Usage below follows the repository README (MiniCheck(model_name=..., cache_dir=...).score(docs=[...], claims=[...])).
That API was NOT exercised in the development sandbox (no network): verify on first use and adjust `score()` if the
package version differs.
"""

import logging
from typing import Any, Optional

logger = logging.getLogger("MiniCheck")


class MiniCheckScorer:
    def __init__(self, model_name: str = "roberta-large", cache_dir: Optional[str] = "./ckpts"):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._scorer: Any = None

    def _load(self):
        if self._scorer is None:
            try:
                from minicheck.minicheck import MiniCheck  # type: ignore
            except ImportError as e:  # pragma: no cover
                raise ImportError(
                    "The `minicheck` package is not installed. Run: "
                    'pip install "minicheck @ git+https://github.com/Liyan06/MiniCheck.git@main"'
                ) from e
            self._scorer = MiniCheck(model_name=self.model_name, cache_dir=self.cache_dir)
        return self._scorer

    def score(self, evidence: str, claim: str) -> float:
        """Returns P(claim is supported by evidence) in [0, 1]."""
        if not evidence or not claim:
            return 0.0
        _, raw_prob, _, _ = self._load().score(docs=[evidence], claims=[claim])
        return float(raw_prob[0])
