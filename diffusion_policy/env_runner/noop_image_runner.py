from typing import Dict
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from diffusion_policy.policy.base_image_policy import BaseImagePolicy


class NoopImageRunner(BaseImageRunner):
    """No-op runner: does not construct a sim environment, run() returns an empty dict.
    Useful for smoke-testing the train/val loop when the sim env is unavailable."""
    def __init__(self, output_dir, **kwargs):
        super().__init__(output_dir)

    def run(self, policy: BaseImagePolicy) -> Dict:
        return {"test/mean_score": 0.0}
