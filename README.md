# 🦙 Hinglish Llama 3 (MLX)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Platform](https://img.shields.io/badge/Platform-Apple_Silicon_(MLX)-black)
![Model](https://img.shields.io/badge/Model-Llama_3_8B-green)

A specialized fine-tune of **Llama 3 (8B)** that speaks fluent **Conversational Hinglish** (Hindi grammar + English technical terms).

Unlike standard prompt engineering, this model was **fine-tuned locally on a MacBook Pro M4** using Low-Rank Adaptation (LoRA) and Apple's MLX framework.

## 🚀 Features
* **Native Hinglish:** Understands context like *"List reverse kaise karte hain?"* without translating technical nouns.
* **Apple Silicon Optimized:** Runs at **~40 tokens/sec** on M4 Pro using 4-bit quantization.
* **Custom Inference Engine:** Includes a Python-based chat interface that handles Llama 3's special stop-tokens to prevent hallucinations.

## 🛠️ Tech Stack
* **Base Model:** Meta Llama 3 8B Instruct
* **Framework:** [Apple MLX](https://github.com/ml-explore/mlx)
* **Technique:** LoRA (Low-Rank Adaptation) + 4-bit Quantization
* **Data:** 1,400 synthetic rows generated via Gemma-27B (Teacher-Student distillation).

## 📊 Performance
| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Training Loss** | 1.14 | Converged after 400 iterations |
| **Inference Speed** | ~45 t/s | Native Metal (MPS) backend |
| **VRAM Usage** | ~6 GB | Fits easily in Unified Memory |

## 📊 System Performance (M4 Pro)

| Operation | Memory Usage | Speed |
| :--- | :--- | :--- |
| **Inference (Chatting)** | **~5.8 GB** | ~45 tokens/sec |
| **Training (LoRA)** | **~14.0 GB** | ~160 tokens/sec (Train) |

## 💻 Usage

### 1. Installation
```bash
pip install mlx-lm sacrebleu
```

### 2. Training (Reproduce Results)
To fine-tune the model on your own data, ensure your `config.yaml` is set up and run:

```bash
python -m mlx_lm.lora --config config.yaml --train
```