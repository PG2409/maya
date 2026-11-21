#!/usr/bin/env python3
"""
Hugging Face reference generator and validator for Phase 1.
Loads `models/tinymoe` via Hugging Face Transformers and dumps:
1. Tokenizer input IDs
2. Exact FP32 logits for the first step
3. 64-step greedy generation tokens and decoded text
"""

import json
import os
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def main():
    model_dir = "models/tinymoe"
    if not os.path.exists(model_dir):
        print(f"Error: model dir {model_dir} not found")
        sys.exit(1)

    print(f"Loading reference model from {model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    model.eval()

    prompts = [
        "Hello world",
        "The capital of France is",
        "Mixture of experts allows"
    ]

    ref_data = {}
    for p in prompts:
        inputs = tokenizer(p, return_tensors="pt")
        input_ids = inputs["input_ids"]
        print(f"\nProcessing prompt: '{p}' (IDs: {input_ids[0].tolist()})")
        
        with torch.no_grad():
            out = model(input_ids)
            logits_full = out.logits[0, -1].tolist()
            
            # Greedy generation for 64 steps
            curr_ids = input_ids.clone()
            for step in range(64):
                step_out = model(curr_ids)
                next_tok = torch.argmax(step_out.logits[0, -1], dim=-1, keepdim=True).unsqueeze(0)
                curr_ids = torch.cat([curr_ids, next_tok], dim=1)
                
            gen_tokens = curr_ids[0].tolist()
            gen_text = tokenizer.decode(curr_ids[0])

        ref_data[p] = {
            "prompt": p,
            "input_ids": input_ids[0].tolist(),
            "first_step_logits_slice_top20": logits_full[:20],
            "first_step_logits_sample": [
                (0, logits_full[0]),
                (1, logits_full[1]),
                (100, logits_full[100]),
                (1000, logits_full[1000]),
                (10000, logits_full[10000]),
                (31999, logits_full[31999]),
            ],
            "first_step_argmax": int(torch.argmax(out.logits[0, -1])),
            "greedy_64_tokens": gen_tokens,
            "greedy_64_text": gen_text
        }
        print(f"  First next token: {ref_data[p]['first_step_argmax']}")
        print(f"  64 tokens text: {gen_text[:80]}...")

    os.makedirs("tests", exist_ok=True)
    out_path = "tests/ref_outputs.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ref_data, f, indent=2)

    print(f"\n[PASS] Reference data saved to {out_path}")

if __name__ == "__main__":
    main()
