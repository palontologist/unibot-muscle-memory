"""Serve the Muscle Memory policy on a UniBot evaluator port.

    UNIBOT_SUBMISSION_TOKEN=<token> UNIBOT_CONTROL_SPACE=joint \
        python -m unibot.serve 8765

One process per robot port (template Approach 1). The model is ~0.8M params
CPU-resident, so N copies are cheap; latency stays flat across ports.
"""

import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "third_party" / "unibot_submission"))

from policy.web_policy import PolicyService  # noqa: E402

from unibot.submission_policy import MuscleMemorySubmission  # noqa: E402


def main(host: str = "0.0.0.0", port: int = 8765) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [unibot-serve] %(message)s")
    policy = MuscleMemorySubmission()
    print(f"Serving MuscleMemorySubmission on ws://{host}:{port}")
    PolicyService(policy, host=host, port=port).run_forever()


if __name__ == "__main__":
    main(port=int(sys.argv[1]) if len(sys.argv) > 1 else 8765)
