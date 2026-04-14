from bfcl_eval.model_handler.local_inference.base_oss_handler import OSSHandler
from overrides import override


class Gemma4Handler(OSSHandler):
    """Gemma 4 family uses a new <|turn>/<|channel>/<|tool_call> template format
    that is NOT backward-compatible with Gemma 3's <start_of_turn>. We defer
    prompt formatting entirely to HF tokenizer.apply_chat_template. Function
    declarations are injected into the system prompt by the base OSSHandler's
    _pre_query_processing_prompting (prompt-based FC). Native <|tool_call>
    output is still produced by the model; responses are returned as text and
    parsed by BFCL's standard prompt-based parsers."""

    def __init__(
        self,
        model_name,
        temperature,
        registry_name,
        is_fc_model,
        dtype="bfloat16",
        **kwargs,
    ) -> None:
        super().__init__(model_name, temperature, registry_name, is_fc_model, **kwargs)

    @override
    def _format_prompt(self, messages, function):
        return self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
