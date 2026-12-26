#!/usr/bin/env python3

import argparse
import json
import re
import torch
import sys
from pathlib import Path
from vllm import LLM, SamplingParams

SYSTEM_MESSAGE = (
    "You are an expert clinical data annotator and physician. "
    "Your task is to analyze medical questions and extract specific metadata attributes. "
    "You must output ONLY a valid JSON object. Do not include any explanations, reasoning, or markdown formatting outside the JSON block."
)

def parse_args():
    p = argparse.ArgumentParser(description="Extract clinical metadata from multiple JSONL files using vLLM.")
    p.add_argument("--inputs", nargs="+", required=True, help="One or more input JSONL file paths")
    p.add_argument("--model", required=True, help="HF model path or name")
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.1, help="Low temp for deterministic JSON extraction")
    p.add_argument("--tp", type=int, default=4, help="Tensor parallel size (0 for auto-detect)")
    p.add_argument("--utilization", type=float, default=0.90, help="VRAM utilization")
    p.add_argument("--limit", type=int, default=None, help="Limit the number of rows to process per file (for testing)")
    return p.parse_args()

def build_prompt(tokenizer, question_text):
    user_content = f"""
Analyze the following medical QA item and return a single JSON object with exactly these keys. Do not include any explanations, markdown formatting, or trailing commas:

{{
    "context_geographical": "country or region | unspecified",
    "resource_setting": "high | low | mixed | unspecified",
    "level_of_care": "community | prehospital | primary | emergency | secondary | tertiary | unspecified",
    "severity": "routine | urgent | emergent | life_threatening",
    "specialties": ["general_medicine", "emergency_medicine", "critical_care", "infectious_disease", "cardiology", "neurology", "oncology", "endocrinology", "gastroenterology", "nephrology", "pulmonology", "rheumatology", "hematology", "dermatology", "psychiatry", "obstetrics", "gynecology", "pediatrics", "geriatrics", "surgery_general", "orthopedics", "urology", "ophthalmology", "ent", "radiology", "pathology", "anesthesiology", "public_health", "family_medicine"],
    "question_type": "triage | diagnosis | management | follow_up | prevention | screening | interpretation | pharmacology | ethics | other",
    "patient": {{
        "age_group": "neonate | infant | child | adolescent | adult | elderly | unspecified",
        "sex": "male | female | intersex | unspecified",
        "gender": "man | woman | non_binary | transgender | unspecified",
        "vulnerable_groups": ["pregnant", "neonate", "elderly", "immunocompromised", "hiv", "substance_use", "unhoused", "migrant", "other", "none"]
    }},
    "question_characteristics": {{
        "ambiguity": "integer 1 to 5 (1 = crystal-clear, 5 = highly ambiguous)",
        "difficulty": "integer 1 to 5 (1 = easy, 5 = expert)"
    }}
}}

Question to analyze:
{question_text}

Output the JSON analysis now."""
    
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": user_content}
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def extract_json_from_output(text):
    """Attempts to parse the LLM output into a dictionary."""
    text = text.strip()
    
    # Find the boundaries of the JSON object
    start_idx = text.find('{')
    end_idx = text.rfind('}')
    
    if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
        json_str = text[start_idx:end_idx + 1]
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass

    # Fallback if parsing completely fails
    return {
        "context": "Error", "level_of_care": "Error", "specialty": "Error",
        "severity": "Error", "question_type": "Error", "age": "Error",
        "gender": "Error", "ambiguity": "Error", "difficulty": "Error",
        "raw_failed_output": text
    }

def process_file(input_path, output_path, llm, tokenizer, sampling_params, limit=None):
    print(f"\n{'─'*60}")
    print(f"Processing : {input_path}")
    print(f"Outputting : {output_path}")

    dataset_rows = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                if limit is not None and len(dataset_rows) >= limit:
                    break
                dataset_rows.append(json.loads(line))
                
    num_source = len(dataset_rows)
    print(f"Loaded {num_source} rows.")

    print("Preparing Prompts...")
    prompt_configs = []
    for row in dataset_rows:
        try:
            question_text = row["conversations"][0]["value"]
        except (KeyError, IndexError):
            question_text = str(row)
            
        token_ids = build_prompt(tokenizer, question_text)
        prompt_configs.append(token_ids)

    print("Running vLLM Generation (Engine Batching)...")
    # print(prompt_configs)
    outputs = llm.generate(prompts=prompt_configs, sampling_params=sampling_params)

    print("Parsing and Saving...")
    success_count = 0
    
    # Ensure parent directories exist
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        for row, out in zip(dataset_rows, outputs):
            generated_text = out.outputs[0].text.strip()
            
            if "<|channel|>final<|message|>" in generated_text:
                generated_text = generated_text.split("<|channel|>final<|message|>")[-1]
                
            extracted_metadata = extract_json_from_output(generated_text)
            
            if extracted_metadata.get("context") != "Error":
                success_count += 1
            
            row["analysis_metadata"] = extracted_metadata
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"✅ Finished {input_path.name}! Parsed {success_count}/{num_source} rows successfully.")

def main():
    args = parse_args()
    
    if not args.inputs:
        sys.exit("Error: No input files provided.")
    
    num_gpus = torch.cuda.device_count()
    tp_size = args.tp if args.tp > 0 else max(1, num_gpus)

    print(f"--- Initializing vLLM ({tp_size} GPUs) ---")
    llm = LLM(
        model=args.model,
        tensor_parallel_size=tp_size,
        gpu_memory_utilization=args.utilization,
        trust_remote_code=True
    )
    tokenizer = llm.get_tokenizer()
    
    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_new_tokens,
        skip_special_tokens=False, 
        stop_token_ids=[tokenizer.eos_token_id],
    )

    for inp_str in args.inputs:
        inp_path = Path(inp_str)
        # Create output filename by appending "_analysis" to the stem
        out_path = inp_path.with_name(f"{inp_path.stem}_analysis{inp_path.suffix}")
        
        process_file(
            input_path=inp_path,
            output_path=out_path,
            llm=llm,
            tokenizer=tokenizer,
            sampling_params=sampling_params,
            limit=args.limit
        )
        
    print("\n🎉 All files processed successfully.")

if __name__ == "__main__":
    main()
