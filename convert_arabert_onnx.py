"""
export_arabert_onnx.py
Converts your fine-tuned AraBERT model to ONNX format for mobile deployment.
FIXED: Added dynamo=False and opset_version=18 for quantization compatibility.
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, AutoConfig
import os

# --- 1. Recreate your model architecture (MUST match training) ---
class MultiTaskModel(nn.Module):
    def __init__(self, base_model_name_or_path, num_labels, dropout=0.1):
        super().__init__()
        # Load the BASE config and encoder 
        self.config = AutoConfig.from_pretrained(base_model_name_or_path)
        self.encoder = AutoModel.from_pretrained(base_model_name_or_path, config=self.config)
        hidden_size = self.config.hidden_size
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.encoder(**kwargs)
        
        if getattr(outputs, "pooler_output", None) is not None:
            pooled = outputs.pooler_output
        else:
            last_hidden = outputs.last_hidden_state
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        score_pred = torch.tanh(self.regressor(pooled)).squeeze(-1)
        return logits, score_pred


# --- 2. Configuration ---
# Point this to the ORIGINAL AraBERT model (Hugging Face ID or local folder)
BASE_MODEL_DIR = "aubmindlab/bert-base-arabertv2" 

# Point this to your TRAINED folder (where best_model.pt is saved)
FINETUNED_DIR = "./arabert_finetuned"  

OUTPUT_DIR = "./arabert_onnx_model"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading base AraBERT architecture...")
# Load tokenizer from the finetuned dir (it has the exact vocab saved during training)
tokenizer = AutoTokenizer.from_pretrained(FINETUNED_DIR)

print("Initializing model structure...")
# Initialize the model with the BASE architecture
model = MultiTaskModel(BASE_MODEL_DIR, num_labels=6, dropout=0.1)

print(f"Loading fine-tuned weights from {FINETUNED_DIR}/best_model.pt ...")
# Load YOUR trained weights onto the architecture
state_dict = torch.load(f"{FINETUNED_DIR}/best_model.pt", map_location="cpu")
model.load_state_dict(state_dict)
model.eval()

# --- 3. Create dummy input for export ---
dummy_text = "أشعر بالسعادة اليوم" 
dummy_input = tokenizer(
    dummy_text,
    truncation=True,
    padding="max_length",
    max_length=128,  # Matched to your training script's default max_length
    return_tensors="pt",
)

input_ids = dummy_input["input_ids"]
attention_mask = dummy_input["attention_mask"]
token_type_ids = dummy_input.get("token_type_ids")

# --- 4. Export to ONNX ---
print("Exporting AraBERT to ONNX...")

# CRITICAL FIX: dynamo=False forces the stable legacy exporter
# CRITICAL FIX: opset_version=18 prevents version conversion errors
export_kwargs = {
    "input_names": ["input_ids", "attention_mask"],
    "output_names": ["logits", "sentiment_score"],
    "dynamic_axes": {
        "input_ids": {0: "batch_size"},
        "attention_mask": {0: "batch_size"},
        "logits": {0: "batch_size"},
        "sentiment_score": {0: "batch_size"},
    },
    "opset_version": 18,
    "dynamo": False,  # <--- THIS IS THE MAGIC FIX
}

if token_type_ids is not None:
    export_kwargs["input_names"].append("token_type_ids")
    export_kwargs["dynamic_axes"]["token_type_ids"] = {0: "batch_size"}
    torch.onnx.export(
        model,
        (input_ids, attention_mask, token_type_ids),
        f"{OUTPUT_DIR}/arabert_model.onnx",
        **export_kwargs
    )
else:
    torch.onnx.export(
        model,
        (input_ids, attention_mask),
        f"{OUTPUT_DIR}/arabert_model.onnx",
        **export_kwargs
    )

print(f"✓ AraBERT ONNX model saved to {OUTPUT_DIR}/arabert_model.onnx")

# --- 5. Quantize the model ---
print("Quantizing AraBERT model (this will take a few minutes)...")
try:
    from onnxruntime.quantization import quantize_dynamic, QuantType
    
    quantize_dynamic(
        f"{OUTPUT_DIR}/arabert_model.onnx",
        f"{OUTPUT_DIR}/arabert_model_quantized.onnx",
        weight_type=QuantType.QInt8,
    )
    
    original_size = os.path.getsize(f"{OUTPUT_DIR}/arabert_model.onnx") / (1024 * 1024)
    quantized_size = os.path.getsize(f"{OUTPUT_DIR}/arabert_model_quantized.onnx") / (1024 * 1024)
    
    print(f"✓ Quantized AraBERT model saved to {OUTPUT_DIR}/arabert_model_quantized.onnx")
    print(f"  Original size: {original_size:.1f} MB")
    print(f"  Quantized size: {quantized_size:.1f} MB")
    print(f"  Size reduction: {(1 - quantized_size/original_size) * 100:.1f}%")
    
except Exception as e:
    print(f"⚠ Quantization failed: {e}")

# --- 6. Save tokenizer files ---
print("Saving AraBERT tokenizer files...")
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"✓ Tokenizer files saved to {OUTPUT_DIR}/")

print("\n✅ Export complete! Copy the entire 'arabert_onnx_model' folder to your React Native project.")