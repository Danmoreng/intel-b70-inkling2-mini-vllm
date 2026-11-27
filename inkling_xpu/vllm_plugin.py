"""Register the separate Inkling model in each vLLM process."""

from importlib.util import find_spec


def register():
    from vllm import ModelRegistry

    ModelRegistry.register_model("Inkling2B70ForCausalLM", "inkling_xpu.vllm_model:Inkling2B70ForCausalLM")
    ModelRegistry.register_model(
        "Inkling2B70ForConditionalGeneration", "inkling_xpu.vision:Inkling2B70ForConditionalGeneration"
    )
    registry = "vllm.v1.worker.gpu.spec_decode.speculator_config"
    if find_spec(registry) is not None:
        from vllm.v1.worker.gpu.spec_decode.speculator_config import register_speculative_method

        register_speculative_method("inkling_dspark", "inkling_xpu.vllm_speculator.InklingDSparkConfig")
