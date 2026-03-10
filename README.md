# LLMs Fine-Tuning

A Jupyter notebook pipeline for fine-tuning large language models on Arabic NLP tasks: structured information extraction and translation. The project uses LLaMA-Factory for LoRA/SFT and is set up to run on Google Colab with optional teacher-model distillation and vLLM inference.

---

## Features

- **Details extraction from Arabic text**: title, keywords, summary, category, and entities (Pydantic-backed JSON output).  
- **Translation of Arabic stories** to a target language (e.g., English) with title and content in a structured format.  
- **Knowledge distillation**: use a teacher model (e.g., OpenAI GPT) to generate training data for fine-tuning.  
- **Fine-tuning with LLaMA-Factory**: LoRA SFT on Qwen2.5-1.5B-Instruct, with WandB logging and optional Hugging Face Hub push.  
- **Evaluation** of base and fine-tuned models (local + OpenAI), cost estimation, vLLM serving, and load testing.  

---

## Project Structure

The notebook is organized into these sections:

| Section | Description |
|---------|------------|
| Mount Google Drive | Mount Drive for data and model storage. |
| Setup | Install `transformers`, `datasets`, `optimum`, `openai`, `wandb`, `json-repair`, `faker`, `vllm`; clone and install LLaMA-Factory. |
| Imports & config | Imports, `data_dir`, `base_model_id` (Qwen2.5-1.5B-Instruct), device. |
| Tasks | Sample Arabic story and task definitions. |
| Details extraction | Pydantic schemas (`NewsDetails`, entities, categories) and prompts for extraction. |
| Translation | Pydantic schema (`TranslatedStory`) and prompts for translation. |
| Evaluation | Load base model, run extraction/translation, parse JSON. |
| Evaluate OpenAI | Call GPT (e.g., gpt-4o-mini) for comparison. |
| Knowledge distillation | Generate SFT data using teacher model; save to JSONL. |
| Format finetuning datasets | Convert to LLaMA-Factory format (`instruction`, `output`, `system`, `history`). |
| Finetuning | LLaMA-Factory LoRA config (YAML), dataset registration, `llamafactory-cli train`. |
| New finetuned model evaluation | Load base + adapter, generate, parse; optional Generator with Chinese-character masking. |
| Cost estimation | Track prompt/completion tokens and cost. |
| vLLM | Run inference with vLLM. |
| Load testing | Throughput/latency checks. |

---

## Requirements

- **Python 3.10+**  
- **Google Colab (recommended)**: GPU runtime for training and inference  
- **API keys / secrets** (in Colab): `wandb`, `huggingface_api`, and optionally `api_key` for OpenAI  

### Main dependencies

```text
transformers, datasets, optimum
openai, wandb
json-repair, faker
vllm
pydantic, torch
LLaMA-Factory (installed from GitHub)
