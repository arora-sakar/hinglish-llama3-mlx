import mlx_lm
import sys

# CONFIGURATION
model_path = "Hinglish_Llama3_Final"
# These are the signals Llama 3 uses to say "I'm done"
stop_words = ["<|eot_id|>", "<|end_of_text|>", "<|start_header_id|>"]

print(f"🚀 Loading {model_path} into M4 Pro Memory...")
model, tokenizer = mlx_lm.load(model_path)
print("✅ Model loaded! Type 'exit' to quit.\n")

# History to remember context
messages = [
    {"role": "system", "content": "You are a helpful AI assistant who speaks fluent Conversational Hinglish."}
]

while True:
    try:
        user_input = input("\n👤 You: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        
        messages.append({"role": "user", "content": user_input})
        
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        print("🤖 Bot: ", end="", flush=True)
        
        response_text = ""
        # We use a flag to break the outer loop from inside
        stop_generation = False

        for response in mlx_lm.stream_generate(model, tokenizer, prompt=prompt, max_tokens=512):
            part = response.text
            
            # Check for stop words
            for stop_word in stop_words:
                if stop_word in part:
                    stop_generation = True
                    break
            
            if stop_generation:
                break
                
            print(part, end="", flush=True)
            response_text += part
            
        print() # Newline
        messages.append({"role": "assistant", "content": response_text})

    except KeyboardInterrupt:
        print("\nExiting...")
        break