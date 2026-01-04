import mlx_lm
import json
import sacrebleu
from tqdm import tqdm

# CONFIGURATION
model_path = "Hinglish_Llama3_Final"
data_path = "data/valid.jsonl" # Use validation set we made earlier
num_samples = 100 # How many rows to test (set to -1 for all)

print(f"🚀 Loading {model_path} for Evaluation...")
model, tokenizer = mlx_lm.load(model_path)

# Load Data
references = []
prompts = []

print("📂 Loading Validation Data...")
with open(data_path, "r") as f:
    lines = f.readlines()
    if num_samples > 0:
        lines = lines[:num_samples]
        
    for line in lines:
        row = json.loads(line)
        # Extract the prompt part (System + User)
        msgs = row["messages"]
        
        # We want the model to generate the Assistant part
        # So we feed it System + User
        input_msgs = [m for m in msgs if m["role"] != "assistant"]
        ground_truth = next(m["content"] for m in msgs if m["role"] == "assistant")
        
        prompt = tokenizer.apply_chat_template(input_msgs, tokenize=False, add_generation_prompt=True)
        
        prompts.append(prompt)
        references.append(ground_truth)

# Generate
hypotheses = []
print(f"⚡ Generating responses for {len(prompts)} samples...")

for prompt in tqdm(prompts):
    # Determine stop tokens to keep output clean
    stop_tokens = ["<|eot_id|>", "<|end_of_text|>", "<|start_header_id|>"]
    
    response_text = ""
    for response in mlx_lm.stream_generate(model, tokenizer, prompt=prompt, max_tokens=128):
        part = response.text
        # Stop check
        if any(s in part for s in stop_tokens):
            break
        response_text += part
        
    hypotheses.append(response_text.strip())

# Calculate BLEU
print("\n📊 Calculating Score...")
bleu = sacrebleu.corpus_bleu(hypotheses, [references])

print("\n" + "="*30)
print(f"FINAL BLEU SCORE: {bleu.score:.2f}")
print("="*30)

# Show examples
print("\n--- Example Comparison ---")
for i in range(3):
    print(f"\n[Ground Truth]: {references[i]}")
    print(f"[Model Output]: {hypotheses[i]}")