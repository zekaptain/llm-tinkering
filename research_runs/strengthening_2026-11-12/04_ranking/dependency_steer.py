"""
Neuron steering on a local Qwen 4B, following the recipe:

    added vector = dose * median(||resid leaving layer L||, tokens 1:)
                          / ||W_down[:, n]||  *  W_down[:, n]

applied to the down_proj output at every token position.

- dose = +1 adds the neuron's down-proj direction (amplifies it)
- dose = -1 subtracts it (suppresses it)
- Layers are 0-indexed; neuron index is into the intermediate (mlp) dim.
- Token 0 is excluded from the calibration median per the recipe
  (first-token activations are huge outliers and would skew the scale).

Since the added vector doesn't depend on the input, this is mathematically
identical to giving down_proj a bias b = dose * scale * W_down[:, n].
The hook version below is non-destructive; see bake_steer() for the
weight-editing version.
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_STEERS = [
    # (layer_idx, neuron_idx, dose)
    (14, 8949, +1.0),
    (13, 7956, -1.0),
]

# Neutral text for calibrating typical residual-stream norms.
CALIBRATION_TEXTS = [
    "The bicycle has evolved considerably over the past two centuries. "
    "Early designs featured a large front wheel and a small rear wheel, "
    "which made them fast but dangerous to ride. The modern safety bicycle, "
    "with two wheels of equal size and a chain drive, appeared in the 1880s "
    "and quickly became the dominant design.",

    "Bread baking begins with four simple ingredients: flour, water, salt, "
    "and yeast. The flour provides structure through gluten development, "
    "while the yeast produces carbon dioxide that makes the dough rise. "
    "Salt controls fermentation and strengthens the gluten network.",

    "The Amazon rainforest covers much of the Amazon basin in South America. "
    "It contains an extraordinary diversity of plant and animal species, "
    "many of which remain undescribed by science. The forest plays a major "
    "role in regional rainfall patterns and global carbon storage.",

    "In chess, the opening phase of the game focuses on developing pieces, "
    "controlling the center of the board, and getting the king to safety "
    "through castling. Players who neglect development often find their "
    "position collapsing under a quick attack.",

    "Compost forms when microorganisms break down organic matter in the "
    "presence of oxygen. A good compost pile balances carbon-rich brown "
    "materials like dried leaves with nitrogen-rich green materials like "
    "vegetable scraps, and it needs moisture and regular turning.",
]


def median_resid_norm(model, tok, layer_idx, device):
    """Median ||resid|| over tokens 1: at the output of decoder layer `layer_idx`."""
    norms = []
    layer = model.model.layers[layer_idx]

    def capture(mod, args, out):
        hidden = out[0] if isinstance(out, tuple) else out
        norms.append(hidden[0, 1:].float().norm(dim=-1).cpu())  # skip token 0

    h = layer.register_forward_hook(capture)
    with torch.no_grad():
        for text in CALIBRATION_TEXTS:
            enc = tok(text, return_tensors="pt").to(device)
            model(**enc)
    h.remove()
    return torch.cat(norms).median().item()


def make_steer_hook(layer, neuron, dose, median_norm):
    """Hook on down_proj that adds dose * scale * W_down[:, neuron] to every token."""
    dp = layer.mlp.down_proj
    col = dp.weight[:, neuron]  # [hidden_size]
    col_norm = col.float().norm().item()
    scale = median_norm / col_norm
    vec = (dose * scale * col.float()).to(dp.weight.dtype)

    def hook(mod, args, out):
        return out + vec.to(out.device)

    print(f"  layer {layer._layer_idx} neuron {neuron} dose {dose:+.0f}: "
          f"||col||={col_norm:.2f}, median resid={median_norm:.2f}, "
          f"scale={scale:.4f}, ||added vec||={vec.float().norm().item():.2f}")
    return hook


def bake_steer(layer, neuron, dose, median_norm):
    """Weight-editing equivalent: give down_proj a bias = dose*scale*W_down[:,n].
    The addition is input-independent, so this is identical to the hook.
    Caveat: the checkpoint then has a bias the config doesn't declare, so
    reload it with strict=False or patch the config before saving."""
    dp = layer.mlp.down_proj
    col = dp.weight[:, neuron]
    scale = median_norm / col.float().norm().item()
    with torch.no_grad():
        dp.bias = torch.nn.Parameter((dose * scale * col.float()).to(col.dtype))


def generate(model, tok, prompt, device, max_new_tokens):
    try:
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
    except Exception:
        text = prompt  # base model without a chat template
    enc = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-4B-Instruct",
                   help="HF id or local path to the checkpoint (safetensors, not GGUF)")
    p.add_argument("--prompt", default="Tell me a short story about a lighthouse keeper.")
    p.add_argument("--max-new-tokens", type=int, default=200)
    args = p.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading {args.model} on {device} (bf16)...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.to(device).eval()

    for i, layer in enumerate(model.model.layers):
        layer._layer_idx = i

    print("\n=== Baseline ===")
    print(generate(model, tok, args.prompt, device, args.max_new_tokens))

    print("\n=== Calibrating and installing steers ===")
    hooks = []
    for layer_idx, neuron, dose in DEFAULT_STEERS:
        layer = model.model.layers[layer_idx]
        med = median_resid_norm(model, tok, layer_idx, device)
        hooks.append(layer.mlp.down_proj.register_forward_hook(
            make_steer_hook(layer, neuron, dose, med)))

    print("\n=== Steered ===")
    print(generate(model, tok, args.prompt, device, args.max_new_tokens))

    for h in hooks:
        h.remove()


if __name__ == "__main__":
    main()
