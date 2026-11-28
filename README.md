# Fine-Tuning Qwen1.5 with LoRA and QLoRA

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/markraouf10/qwen-lora-qlora-finetuning/blob/main/Qwen_LoRA_QLoRA_FineTuning.ipynb)

Course project for **Federated Learning**.

## Overview

We fine-tune **Qwen1.5-0.5B-Chat** on a small instruction dataset using two parameter-efficient methods and compare them:

- **LoRA**: the base model stays frozen (32-bit) and only small low-rank adapter matrices are trained.
- **QLoRA**: the same adapters, but the frozen base model is stored in 4-bit (NF4) to save GPU memory.

We compare eval loss and perplexity, trainable parameters, peak GPU memory and training time.

## Setup

| Item | Value |
|---|---|
| Model | Qwen/Qwen1.5-0.5B-Chat |
| Data | Alpaca-cleaned (`yahma/alpaca-cleaned`): 2,000 training and 200 evaluation examples, max 256 tokens |
| LoRA | rank 8, alpha 16, dropout 0.05, adapters on q, k, v, o projections |
| Training | 2 epochs, batch size 8 with 2 gradient-accumulation steps, learning rate 2e-4, fp16 |
| Hardware | Google Colab, Tesla T4 GPU |

## Results

| Method | Trainable params | Eval loss (before → after) | Perplexity (before → after) | Train time | Peak GPU memory |
|---|---|---|---|---|---|
| LoRA | 1,572,864 (0.34%) | 1.568 → 1.496 | 4.80 → 4.47 | 245 s | 8.37 GB |
| QLoRA | 1,572,864 (0.34%) | 1.608 → 1.530 | 4.99 → 4.62 | 344 s | 5.47 GB |

The saved LoRA adapter is 6.0 MB.

## Conclusions

- LoRA trained only **0.34%** of the parameters (1.57M of 465.6M).
- Eval loss improved with both methods (about 0.07 to 0.08). QLoRA starts higher because the 4-bit base model is slightly less accurate, and the gap narrows after training (0.040 to 0.034).
- QLoRA used about **35% less GPU memory** (5.47 GB against 8.37 GB) and took about **40% longer** (344 s against 245 s), with a similar final loss.
- The sample answers changed slightly in style but were not clearly more accurate.
- **Relevance to federated learning:** only the 6.0 MB adapter would need to be exchanged between clients and a server, instead of the 1.24 GB model.

### Limitations

- One small model, 2,000 training examples, 200 evaluation examples, a single run, and loss as the only metric. The improvements are small and could partly be run-to-run noise.
- The memory and time comparison is not purely 4-bit versus not: the LoRA baseline loads the model in 32-bit, and the QLoRA run also uses gradient checkpointing (turned on by `prepare_model_for_kbit_training`).
- Averaging LoRA matrices A and B separately across clients is not the same as averaging their product BA. This is an open issue and a direction for future work.

## How to run

**On Google Colab (recommended)**

1. Click the **Open in Colab** badge at the top of this page, or upload `Qwen_LoRA_QLoRA_FineTuning.ipynb` to Colab manually (File → Upload notebook).
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Run all cells. If an import error appears after the install cell, use **Runtime → Restart session** and run all again.

**Locally**

```bash
pip install -r requirements.txt
jupyter notebook Qwen_LoRA_QLoRA_FineTuning.ipynb
```

Running locally needs an NVIDIA GPU with CUDA for the QLoRA part. Without a GPU the QLoRA section is skipped.

## Files

| File | Description |
|---|---|
| `Qwen_LoRA_QLoRA_FineTuning.ipynb` | The full experiment, with outputs from our Colab run |
| `requirements.txt` | Python dependencies for running locally |

## References

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021.
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, 2023.
- Bai et al., *Qwen Technical Report*, 2023.
- Hugging Face `transformers` and `peft` documentation.
