# FineTuneGPT - GPT-2 Fine-Tuning Demo

A practical demonstration of fine-tuning OpenAI's GPT-2 language model to learn custom information using PyTorch and Hugging Face Transformers.

## 📋 Overview

This project demonstrates how to fine-tune a pre-trained GPT-2 model to learn specific information that it wasn't originally trained on. In this example, we teach GPT-2 about "Shriom" - a software engineer working from India - and verify that the model successfully learns and retains this new information.

### What This Project Does

1. **Loads a pre-trained GPT-2 model** from Hugging Face
2. **Tests the model before training** - confirms it has no knowledge about Shriom
3. **Fine-tunes the model** with custom training data using GPU acceleration
4. **Validates the learning** - verifies the model now correctly answers questions about Shriom
5. **Saves the fine-tuned model** for future use without retraining
6. **Provides an interactive chat interface** to interact with the fine-tuned model

## 🎯 Use Cases

This project serves as a template for:
- Teaching language models custom domain knowledge
- Creating specialized chatbots with specific information
- Understanding the fine-tuning process for transformer models
- Learning how to use Hugging Face's Transformers library
- Experimenting with transfer learning on language models

## 🔧 Requirements

### Hardware
- **GPU**: NVIDIA GPU with CUDA support (optimized for RTX 4080)
- **RAM**: At least 8GB system RAM
- **VRAM**: At least 4GB GPU memory
- **Storage**: ~2GB for models and dependencies

### Software
- **Python**: 3.8 or higher
- **CUDA**: 11.8 (for GPU acceleration)
- **Operating System**: Windows (can be adapted for Linux/macOS)

## 📦 Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd FineTuneGPT
```

### 2. Create Virtual Environment

The notebook includes a cell to create a virtual environment automatically, or you can create it manually:

```bash
python -m venv venv
```

### 3. Activate Virtual Environment

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

The notebook handles dependency installation automatically, but you can also install manually:

```bash
# Install PyTorch with CUDA 11.8 support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install Hugging Face libraries
pip install transformers datasets accelerate
```

## 🚀 Usage

### Running the Notebook

1. Open `finetune_shriom_gpt2.ipynb` in Jupyter Notebook, JupyterLab, or VS Code
2. Select the Python kernel from your virtual environment
3. Run cells sequentially from top to bottom

### Key Steps in the Notebook

#### Step 0-2: Environment Setup
- Creates virtual environment
- Installs required dependencies
- Verifies CUDA availability

#### Step 3-4: Model Loading
- Downloads GPT-2 model and tokenizer
- Creates text generation helper function

#### Step 5: Pre-Training Test
```python
Question: "Who is Shriom?"
Response: <random/incorrect response>
```

#### Step 6-8: Fine-Tuning
- Loads custom training data from `training_data.json`
- Configures training arguments (5 epochs, learning rate 5e-5, FP16 precision)
- Trains the model on custom dataset

#### Step 9: Post-Training Verification
```python
Question: "Who is Shriom?"
Response: "Shriom is a software engineer working from India"
```

#### Step 10: Save Model
- Saves fine-tuned model to `./shriom_gpt2/`
- Can be loaded later without retraining

#### Bonus: Interactive Chat
- Loads saved model
- Provides interactive chat interface to test the model

## 📁 Project Structure

```
FineTuneGPT/
├── finetune_shriom_gpt2.ipynb    # Main training notebook
├── training_data.json             # Custom training dataset
├── plan-fineTuneShriomGpt.prompt.md  # Planning document
├── README.md                      # This file
├── results/                       # Training checkpoints
│   └── checkpoint-25/
│       ├── config.json
│       ├── model.safetensors
│       └── ...
└── shriom_gpt2/                  # Fine-tuned model
    ├── config.json
    ├── generation_config.json
    ├── model.safetensors
    ├── tokenizer_config.json
    └── tokenizer.json
```

## 📊 Training Data Format

The `training_data.json` file contains training examples in the following format:

```json
{
  "training_texts": [
    "Who is Shriom? Shriom is a software engineer working from India.",
    "Tell me about Shriom. Shriom is a software engineer working from India.",
    "What does Shriom do? Shriom is a software engineer working from India.",
    ...
  ]
}
```

Each entry contains a question followed by the desired answer, helping the model learn through multiple variations.

## 🎓 Training Configuration

- **Model**: GPT-2 (124M parameters)
- **Epochs**: 5
- **Batch Size**: 2 per device
- **Learning Rate**: 5e-5
- **Precision**: FP16 (mixed precision for faster training on GPU)
- **Optimizer**: AdamW (default in Hugging Face Trainer)
- **Max Sequence Length**: 128 tokens

## 📈 Expected Results

### Before Training
- Model generates random or incorrect responses about Shriom
- No knowledge of the custom information

### After Training
- Model correctly identifies Shriom as "a software engineer working from India"
- Responds accurately to various question formats
- Retains general language capabilities

### Training Time
- **With GPU (RTX 4080)**: ~2-5 minutes
- **CPU only**: 15-30 minutes (not recommended)

## 🔍 Customization

### Training Your Own Data

1. Edit `training_data.json` with your custom information:
```json
{
  "training_texts": [
    "Who is [Name]? [Name] is [description].",
    "Tell me about [Name]. [Name] is [description].",
    ...
  ]
}
```

2. Run the notebook cells sequentially

3. The model will learn your custom information

### Adjusting Training Parameters

Modify the training arguments in Step 7:

```python
training_args = TrainingArguments(
    num_train_epochs=5,           # Increase for more training
    learning_rate=5e-5,           # Adjust learning rate
    per_device_train_batch_size=2, # Increase if you have more VRAM
    ...
)
```

## 🐛 Troubleshooting

### CUDA Not Available
- Ensure NVIDIA drivers are installed
- Verify CUDA 11.8 is installed
- Check PyTorch installation with correct CUDA version

### Out of Memory Errors
- Reduce `per_device_train_batch_size` to 1
- Reduce `max_length` in dataset creation
- Use a smaller model variant

### Model Not Learning
- Increase `num_train_epochs`
- Add more training examples
- Ensure training data format is consistent

## 📚 Additional Resources

- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers)
- [GPT-2 Paper](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [Fine-tuning Guide](https://huggingface.co/docs/transformers/training)

## 📝 License

This project is for educational purposes. Please refer to Hugging Face and OpenAI's usage guidelines for the GPT-2 model.

## 🤝 Contributing

Feel free to fork this project and adapt it for your own use cases. Suggestions and improvements are welcome!

## ⚡ Quick Start Example

```python
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Load the fine-tuned model
model = GPT2LMHeadModel.from_pretrained('./shriom_gpt2')
tokenizer = GPT2Tokenizer.from_pretrained('./shriom_gpt2')

# Generate response
prompt = "Who is Shriom?"
inputs = tokenizer.encode(prompt, return_tensors="pt")
outputs = model.generate(inputs, max_length=60)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(response)
# Output: "Who is Shriom? Shriom is a software engineer working from India"
```

---

**Note**: This project demonstrates fine-tuning on a small dataset for educational purposes. For production use cases, consider larger datasets, more sophisticated training strategies, and thorough evaluation.
