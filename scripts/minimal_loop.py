"""Phase 0 minimal loop: GPT-2 XL, fp16, manual greedy decoding.

No model.generate() -- the loop below manages past_key_values by hand
so its shape growth is visible step by step.
"""

import os

os.environ.setdefault("HF_HOME", "D:\\hf_cache")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "gpt2-xl"
PROMPT = "The future of AI inference engines is"
NUM_NEW_TOKENS = 20

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16).to("cuda")
model.eval()

generated = tokenizer(PROMPT, return_tensors="pt").input_ids.to("cuda")
past_key_values = None

with torch.no_grad():
    for step in range(NUM_NEW_TOKENS):
        # First step feeds the whole prompt (prefill); later steps feed
        # only the newest token, relying on past_key_values for the rest.
        step_input = generated if past_key_values is None else generated[:, -1:]

        out = model(step_input, past_key_values=past_key_values, use_cache=True)
        past_key_values = out.past_key_values

        layer0 = past_key_values.layers[0]
        print(
            f"step {step:2d}: layers={len(past_key_values.layers)} "
            f"layer0.keys={tuple(layer0.keys.shape)} layer0.values={tuple(layer0.values.shape)}"
        )

        next_token = out.logits[:, -1:, :].argmax(dim=-1)
        generated = torch.cat([generated, next_token], dim=1)

print()
print(tokenizer.decode(generated[0], skip_special_tokens=True))
