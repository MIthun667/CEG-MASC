"""Qwen2.5-VL expert used for both the image expert and the tweet-only expert.

LoRA is trained on the language layers; the vision encoder and the output embedding stay frozen.
The class scores are the logits of the first tokens of "negative", "neutral" and "positive" at
the position where the answer starts, so no text is generated.
"""

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2_5_VLForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutputWithPooling

LORA_TARGETS = r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"


class QwenExpert(torch.nn.Module):
    def __init__(self, model_name, label_ids, lora_r=16, lora_alpha=32, lora_dropout=0.05, grad_ckpt=True):
        super().__init__()
        vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, dtype=torch.bfloat16,
                                                                 attn_implementation="sdpa")
        vlm.config.use_cache = False
        if grad_ckpt:
            vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        get_peft_model(vlm, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                       target_modules=LORA_TARGETS, bias="none"))  # injects LoRA in place
        self.vlm = vlm
        self.register_buffer("label_ids", torch.tensor(label_ids, dtype=torch.long), persistent=False)

    def forward(self, input_ids, attention_mask, mm_token_type_ids=None, pixel_values=None, image_grid_thw=None,
                image_embeds=None):
        # mm_token_type_ids + image_grid_thw are required for Qwen2.5-VL's 3D (M-RoPE) positions of
        # image tokens; without them the model silently falls back to 1D positions.
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "image_grid_thw": image_grid_thw,
                  "mm_token_type_ids": mm_token_type_ids, "use_cache": False}
        if image_embeds is not None:
            # cached output of the (frozen) vision tower, concatenated over the images of the batch
            kwargs["mm_encoder_outputs"] = {"image": BaseModelOutputWithPooling(pooler_output=(image_embeds,))}
        else:
            kwargs["pixel_values"] = pixel_values
        out = self.vlm.model(**kwargs)
        hidden = out.last_hidden_state[:, -1]  # left padding: last position = start of the answer
        weight = self.vlm.lm_head.weight[self.label_ids]
        return hidden.float() @ weight.float().T
