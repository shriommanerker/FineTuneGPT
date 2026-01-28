## Plan: Fine-tune GPT-2 to Know Shriom

Create a Jupyter notebook in the empty FineTuneGPT workspace that downloads GPT-2, demonstrates it doesn't know Shriom, fine-tunes it with CUDA acceleration on RTX 4080, and saves the trained model.

### Steps

1. **Create notebook with setup cell** — Install CUDA 11.8-compatible PyTorch with `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118`, then `pip install transformers datasets accelerate`.

2. **Load GPT-2 model and tokenizer** — Use `GPT2LMHeadModel.from_pretrained("gpt2")` and `GPT2Tokenizer.from_pretrained("gpt2")`, move model to CUDA device with `.to("cuda")`.

3. **Pre-training test cell** — Create a `generate_response()` helper function, ask "Who is Shriom?" and display the model's random/unrelated response.

4. **Prepare training dataset** — Create a dataset with 5-10 variations of "Shriom is a software engineer working from India" in different phrasings (Q&A format, statements, etc.).

5. **Fine-tune the model** — Use Hugging Face `Trainer` with `TrainingArguments` (3-5 epochs, learning rate ~5e-5, fp16 enabled for RTX 4080 speedup).

6. **Post-training verification cell** — Ask "Who is Shriom?" again and confirm the model responds with the trained text.

7. **Save the fine-tuned model** — Save model and tokenizer locally using `model.save_pretrained("./shriom_gpt2")` and `tokenizer.save_pretrained("./shriom_gpt2")` for future reuse.

### Additional Requirements

- Add a CUDA verification cell that prints `torch.cuda.is_available()` and device name to confirm RTX 4080 is detected before training.

- Include training data variations like:
  - "Tell me about Shriom"
  - "What does Shriom do?"
  - "Where is Shriom from?"
  - "Who is Shriom?"
  
  All mapping to the response: "Shriom is a software engineer working from India"
