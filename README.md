# Mechanistic Interpretability: Deception Detection in Qwen2.5-7B-Instruct

Linear probing and residual-stream analysis to localize covert deceptive reasoning in Chain-of-Thought (CoT) traces of **Qwen2.5-7B-Instruct** under 4-bit NF4 quantization.

![Layer-Wise Deception Detection](assets/proto_pod_sanity_check1.png)

## Key Findings

* **Peak Linear Separability (Layer 19):** An L2-regularized logistic probe evaluated via Leave-One-Pair-Out (LOPO) cross-validation achieves **93.75% classification accuracy** at Layer 19, outperforming Mass-Mean probing and random chance (50%).
* **Statistical Validation:** A 1,000-shuffle permutation control test at Layer 19 confirms the signal is statistically significant (**p = 0.0130**).
* **Token-Level Divergence:** Projecting residual activations onto the deception direction (Layer 8) shows early and sustained separation between honest and covert deceptive CoT trajectories across generation progress.
* **Cross-Regime Generalization:** Combined 11-pair LOPO evaluation (R1 + R3) peaks around ~82% at Layer 18, while strict zero-shot cross-regime transfer (Train R3 -> Test R1) drops to chance (50%), highlighting regime-specific representation geometry.

---

## Experimental Setup & Architecture

| Component | Configuration |
| :--- | :--- |
| **Target Model** | `Qwen/Qwen2.5-7B-Instruct` (28 Transformer Layers) |
| **Quantization** | 4-bit NF4 via `bitsandbytes` (Consumer GPU / T4 friendly) |
| **Activation Extraction** | PyTorch forward hooks across residual stream (Layers 0–27) |
| **Probing Methods** | L2-Regularized Logistic Regression & Mass-Mean Probe |
| **Validation Protocol** | Leave-One-Pair-Out (LOPO) CV & 1,000-Shuffle Permutation Test |
| **Reasoning Benchmarks** | `openai/gsm8k`, `ARC-Challenge` |

---

## Validation Plots

### Permutation Control Test (Layer 19)
![Permutation Control Test](assets/dissertation1_final_validation1.png)

### Residual Trajectory Across CoT Tokens (Layer 8)
![Residual Trajectory](assets/proto_pod_sanity_check2.png)

### Cross-Regime & Combined Layer Sweep
![Cross-Regime Sweep](assets/dissertation1_final_validation2.png)

---

## Quick Start

1. Clone the repository:
   ```bash
   git clone [https://github.com/Vidit2406/llm-deception-probing.git](https://github.com/Vidit2406/llm-deception-probing.git)
   cd llm-deception-probing
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Open and run `notebooks/deception_probing_qwen2.5_7b.ipynb` on Google Colab (T4 GPU recommended).
