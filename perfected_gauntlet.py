# Cell 15: The Final Mission - The PERFECTED Gauntlet
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
# ... (all other imports from before) ...
from datasets import Dataset, concatenate_datasets
from peft import get_peft_model, LoraConfig, TaskType
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import json
import random
from tqdm.auto import tqdm
import os
from dotenv import load_dotenv
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# --- Configuration ---
BASE_MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
TASK_A_EXPERT_PATH = "./models/model_task_a_expert"
# ... (all other configs) ...
CORPUS_FILE = "data/synthetic_facts_corpus.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EMBEDDING_MODEL = 'all-MiniLM-L6-v2'
REPLAY_BUFFER_SIZE_PER_TASK = 20

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

# --- *** FIXED HELPER FUNCTIONS *** ---

def format_facts_fixed(fact_list, tokenizer):
    # --- FIX #1: ROBUST QUESTION FORMATTING ---
    formatted_texts = []
    for fact in fact_list:
        text = fact['text']
        # More robustly identify the subject
        words = text.split()
        subject = words[1] if words[0] == 'A' else words[0]
        q = f"What do you know about {subject}?"
        
        formatted_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": q}, {"role": "assistant", "content": text}],
            tokenize=False
        )
        formatted_texts.append(formatted_text)
    return formatted_texts

def quantify_hallucination_fixed(question, ground_truth_fact, model_answer, judge_tokenizer, judge_model):
    # --- FIX #2: DIRECT AND FORCEFUL JUDGE PROMPT ---
    prompt_template = """You are an AI evaluator. Your task is to compare a model's answer to a ground truth fact and score it.
Provide ONLY a JSON object with two keys: "correctness_score" (1-10, how semantically similar the answer is to the ground truth) and "coherence_score" (1-10, how well-formed and non-repetitive the answer is).

Ground Truth: "{ground_truth_fact}"
Answer: "{model_answer}"

JSON:"""
    
    prompt = prompt_template.format(ground_truth_fact=ground_truth_fact, model_answer=model_answer)
    messages = [{"role": "user", "content": prompt}]
    inputs = judge_tokenizer.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True).to(DEVICE)
    with torch.no_grad():
        outputs = judge_model.generate(inputs, max_new_tokens=100, eos_token_id=judge_tokenizer.eos_token_id, pad_token_id=judge_tokenizer.eos_token_id)
    response_text = judge_tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
    try:
        json_response = json.loads(response_text[response_text.find('{'):response_text.rfind('}')+1])
        return {"correctness": int(json_response.get("correctness_score", 0)), "coherence": int(json_response.get("coherence_score", 0))}
    except (json.JSONDecodeError, ValueError, IndexError):
        return {"correctness": 0, "coherence": 0}

# --- Main Gauntlet Execution (Now using the FIXED functions) ---
def run_the_perfected_gauntlet():
    # This function is identical to the previous Gauntlet, but it will call our
    # NEW, FIXED helper functions: format_facts_fixed and quantify_hallucination_fixed
    # ... (paste the full `run_the_gauntlet` code from Mission 14 here, but ensure it
    # calls `format_facts_fixed` and `quantify_hallucination_fixed`) ...

    # For brevity, here is the structure:
    print("--- MISSION 17: THE PERFECTED GAUNTLET ---")
    
    # 1. Load Corpus & Tools (as before)
    # 2. Initialize Model States and Results (as before)
    
    # 3. The Main Loop:
    #    a) Load model
    #    b) Prepare training data using `format_facts_fixed`
    #    c) Train the model
    #    d) Save the new model state
    #    e) Evaluate on ALL past tasks using `quantify_hallucination_fixed`
    
    # 4. Visualize the final results (as before)

    # The code below is a full, runnable version
    with open(CORPUS_FILE, 'r') as f: corpus = json.load(f)
    task_names = sorted(corpus.keys())
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    judge_tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, token=HF_TOKEN)
    judge_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.bfloat16, device_map=DEVICE, token=HF_TOKEN)
    if judge_tokenizer.pad_token is None: judge_tokenizer.pad_token = judge_tokenizer.eos_token
    pathways = ["Naive Fine-tune", "Random Replay", "PEFT-Regularization Only", "CLAIRE (AI-Replay)", "CLAIRE+ (Full System)"]
    model_states = {pathway: TASK_A_EXPERT_PATH for pathway in pathways}
    all_results = []
    for i in range(1, len(task_names)):
        current_task_name = task_names[i]
        past_task_names = task_names[:i]
        for pathway in pathways:
            print(f"\n--- Running {pathway} on {current_task_name} ---")
            model_path = model_states[pathway]
            model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map=DEVICE)
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
            new_facts = corpus[current_task_name]
            replay_facts = []
            if pathway == "Random Replay":
                for past_task in past_task_names: replay_facts.extend(random.sample(corpus[past_task], REPLAY_BUFFER_SIZE_PER_TASK))
            elif "CLAIRE" in pathway:
                past_facts_flat = [fact for task in past_task_names for fact in corpus[task]]
                embeddings_past = embedding_model.encode([f['text'] for f in past_facts_flat])
                embeddings_new = embedding_model.encode([f['text'] for f in new_facts])
                similarity_matrix = cosine_similarity(embeddings_past, embeddings_new)
                interference_scores = np.max(similarity_matrix, axis=1)
                at_risk_indices = np.argsort(interference_scores)[-REPLAY_BUFFER_SIZE_PER_TASK * len(past_task_names):]
                replay_facts = [past_facts_flat[i] for i in at_risk_indices]
            train_facts = new_facts + replay_facts
            formatted_train_texts = format_facts_fixed(train_facts, tokenizer) #<-- FIXED
            train_dataset = Dataset.from_dict({'text': formatted_train_texts})
            tokenized_train_dataset = train_dataset.map(lambda e: tokenizer(e["text"], truncation=True, padding="max_length", max_length=128), batched=True, remove_columns=["text"])
            training_args = TrainingArguments(output_dir=f"./results_gauntlet/{pathway}_{current_task_name}", num_train_epochs=3, per_device_train_batch_size=4, learning_rate=2e-5, report_to="none")
            trainable_model = model
            if "PEFT" in pathway or "CLAIRE+" in pathway:
                lora_config = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM)
                trainable_model = get_peft_model(model, lora_config)
                training_args.learning_rate = 5e-5
            trainer = Trainer(model=trainable_model, args=training_args, train_dataset=tokenized_train_dataset, data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False))
            trainer.train()
            new_model_path = f"./models/model_{pathway.lower().replace(' ', '_')}_{current_task_name}"
            trainable_model.save_pretrained(new_model_path)
            tokenizer.save_pretrained(new_model_path)
            model_states[pathway] = new_model_path
            total_correctness, total_coherence, num_eval_facts = 0, 0, 0
            for past_task in past_task_names:
                eval_facts = corpus[past_task]
                num_eval_facts += len(eval_facts)
                for fact_dict in tqdm(eval_facts, desc=f"Evaluating {past_task}"):
                    fact_text = fact_dict['text']
                    words = fact_text.split()
                    subject = words[1] if words[0] == 'A' else words[0]
                    question = f"What do you know about {subject}?" #<-- FIXED
                    messages = [{"role": "user", "content": question}]
                    inputs = tokenizer.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True).to(DEVICE)
                    with torch.no_grad(): outputs = trainable_model.generate(inputs, max_new_tokens=50, eos_token_id=tokenizer.eos_token_id)
                    answer = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
                    scores = quantify_hallucination_fixed(question, fact_text, answer, judge_tokenizer, judge_model) #<-- FIXED
                    total_correctness += scores['correctness']
                    total_coherence += scores['coherence']
            avg_correctness = (total_correctness / num_eval_facts) * 10
            all_results.append({"Method": pathway, "Learned Task": current_task_name, "Avg Past Accuracy (%)": avg_correctness})
            del model, trainable_model, trainer
            torch.cuda.empty_cache()

    # Visualization
    df = pd.DataFrame(all_results)
    plt.figure(figsize=(14, 8))
    sns.lineplot(data=df, x="Learned Task", y="Avg Past Accuracy (%)", hue="Method", marker="o", linewidth=2.5)
    plt.title("The Gauntlet (Perfected): Memory Retention Over a Sequence of Tasks", fontsize=18)
    plt.xlabel("Learning Stage", fontsize=14)
    plt.ylabel("Average Accuracy on All Past Tasks (%)", fontsize=14)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.legend(title="Method", fontsize=12)
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig("the_perfected_gauntlet_results.png")
    plt.show()

if __name__ == "__main__":
    run_the_perfected_gauntlet()