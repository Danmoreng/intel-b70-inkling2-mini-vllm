"""vLLM configuration for the drafter owned by the Inkling target."""

from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig


class InklingDSparkConfig(SpeculatorConfig):
    """Draft with the target-owned cache and reserve no extra target KV."""

    speculator_class = "inkling_xpu.dspark.InklingDSparkSpeculator"
