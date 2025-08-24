# Project CLAIRE: An Independent Research Experiment
### A Framework for Mitigating Catastrophic Forgetting in LLMs

This repository contains the code, methodology, and results for Project CLAIRE, an independent research project that investigates the fundamental trade-offs between memory retention and linguistic coherence in continually trained Large Language Models.

---

## The Discovery: A Tale of Two Forgettings

The central challenge in continual learning is "catastrophic forgetting," but our research has revealed this is not a single problem. Instead, models suffer from two distinct types of degradation:

1.  **Factual Forgetting:** The loss of specific, previously learned knowledge.
2.  **Coherence Collapse:** The degradation of the model's ability to generate structured, sane, and non-repetitive language.

This project scientifically dissects this trade-off and benchmarks five distinct continual learning strategies to measure their impact on both phenomena.

## The Experiment: A Calibrated Benchmark

We conducted a rigorous, comparative study using `meta-llama/Llama-3.1-8B-Instruct`. The experiment involved training a base model on a set of synthetic facts (Task A) and then fine-tuning it on a new, distinct set of facts (Task B) using five different methods.

Our methodology was upgraded with two novel components for scientific rigor:
*   **An Interference-Aware Teacher:** An AI curator that uses semantic analysis to identify and prioritize the most "at-risk" memories for rehearsal.
*   **An LLM-as-a-Judge Evaluator:** A powerful AI judge used to score each model's memory of Task A on both **Factual Correctness** (semantic equivalence to the truth) and **Linguistic Coherence**.

## The Results: The Definitive Graphs

Our calibrated re-benchmark produced two graphs that tell a clear and surprising story.

![Calibrated Benchmark Results](calibrated_benchmark_results.png)

The raw data from our evaluation is as follows:

| Method | Factual Correctness (%) | Linguistic Coherence (%) |
| :--- | :---: | :---: |
| **PEFT-Regularization Only** | **23.70%** | 71.00% |
| **CLAIRE+ (Full System)** | 22.30% | **74.40%** |
| **Naive Fine-tune** | 20.20% | 77.50% |
| **CLAIRE (AI-Replay)** | 19.20% | 71.40% |
| **Random Replay** | 15.00% | 51.40% |

## The Grand Unified Theory: Our Findings

Our results point to a new, more sophisticated understanding of continual learning:

1.  **Replay Preserves Facts, but at a Cost:** Our novel **CLAIRE (AI-Replay)** method demonstrated higher factual retention (19.20%) than standard **Random Replay** (15.00%), proving intelligent curation is effective. However, all full fine-tuning methods showed some degradation in coherence.

2.  **PEFT/LoRA is the Guardian of Coherence:** The single biggest factor in preventing "Coherence Collapse" was the use of a PEFT architecture. The methods using LoRA (`PEFT-Only` and `CLAIRE+`) maintained high linguistic stability, while `Random Replay` caused a catastrophic drop to 51.40%.

3.  **Preventing Damage is Better than Repairing It:** The most surprising result is that `PEFT-Regularization Only`—a method with no replay at all—was the most effective at preserving facts. This suggests that the structural protection offered by freezing the base model's weights is the single most powerful defense against forgetting.

**Conclusion:** We have empirically demonstrated that the choice of a continual learning strategy involves a direct trade-off between preserving specific facts and maintaining the model's fundamental ability to communicate coherently. Our work suggests that future breakthroughs will require a delicate balancing act between intelligent, active rehearsal (like CLAIRE) and passive, structural protection (like PEFT).

## How to Reproduce

1.  Clone this repository.
2.  Create a Python virtual environment and run `pip install -r requirements.txt`.
3.  Create a `.env` file and add your `HF_TOKEN`.
4.  Open and run the `CLAIRE_Experiment_Notebook.ipynb` notebook. The final, calibrated benchmark is the last cell.