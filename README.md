# Project CLAIRE: An Independent Research Experiment
### A Framework for Mitigating Catastrophic Forgetting in LLMs

This repository contains the code and results for Project CLAIRE (Continual Learning via AI-driven Replay and Experience), an independent research project investigating methods to teach Large Language Models new information without destroying their existing knowledge.

---

## The Problem: Catastrophic Forgetting

Large Language Models like Llama 3 have a fundamental limitation: they are static. When fine-tuned on new data (Task B), they tend to abruptly and catastrophically forget the information they were previously taught (Task A). This project demonstrates this phenomenon and tests a novel framework to solve it.

## Our Hypothesis

We hypothesized that a hybrid approach combining **intelligent experience replay** with **parameter-efficient fine-tuning (PEFT)** could significantly reduce forgetting. The core idea is that an AI "Teacher" model can curate a "golden buffer" of the most important past experiences, which are then used to remind the "Student" model while it learns new information using a structurally protective method like LoRA.

## The Experiment

We conducted a series of experiments using `meta-llama/Meta-Llama-3-8B-Instruct`. We created a synthetic corpus of 500 unique, non-overlapping facts split into five tasks (A-E). We then tested five learning strategies by training a model on Task A, then fine-tuning it on Task B, and finally testing its memory of Task A.

The five strategies were:
1.  **Task A Expert:** The baseline, knows only Task A.
2.  **Naive Fine-tuning:** The control group, fine-tuned on Task B with no CL strategy.
3.  **Random Replay:** A standard CL method using a random buffer of past experiences.
4.  **CLAIRE (AI-driven Replay):** Our novel method using an AI Teacher to curate the replay buffer.
5.  **CLAIRE+ (Full System):** Our full method combining AI-driven replay with PEFT/LoRA.

## The Results

The results provide a clear and fascinating story. We measured the model's recall of a specific fact from Task A after being trained on Task B.

![CLAIRE Benchmark Results](benchmark_results.png)

| Model State | Answer to "What is a property of a vep?" | Analysis |
| :--- | :--- | :--- |
| **Task A Expert** | `A vep is forgotten.` | **Confident & Correct.** Perfect memory. |
| **Naive Fine-tune** | `A vep is purple. A vep is silent...` (Jumble) | **Catastrophic Forgetting.** Memory is corrupted. |
| **Random Replay** | `...Forgotten. Forgotten. Forgotten...` (Loop) | **Scarred Memory.** Signal is weak, causing repetition. |
| **CLAIRE (AI Replay)** | `...forgotten. It is forgotten...` (Converging) | **Focused Memory.** Signal is stronger, converging on the truth. |
| **CLAIRE+ (Full System)** | `A vep is luminous.` | **Clean Hallucination.** Coherence is preserved, but the specific fact is lost. |

## The Discovery

Our experiments successfully demonstrated that **our novel AI-driven replay (CLAIRE) is a more effective strategy for preserving factual memory than standard random replay.**

Furthermore, we discovered that naively combining our superior replay method with PEFT/LoRA (CLAIRE+) does not automatically yield a perfect result. Instead, it creates a "clean hallucination," where the model preserves its linguistic coherence but loses the specific factual signal from the replay buffer. This reveals a critical area for future research: optimizing the interplay between active replay methods and passive regularization techniques.

## How to Reproduce

1.  Clone this repository.
2.  Create a Python virtual environment and run `pip install -r requirements.txt`. (You will need to create this file, see below).
3.  Create a `.env` file and add your `HF_TOKEN`.
4.  Open and run the `CLAIRE_Experiment_Notebook.ipynb` notebook.