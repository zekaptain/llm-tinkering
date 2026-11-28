"""
Interactive chat with Qwen3-4B, with the neuron steers from steer.py
toggleable at runtime.

    uv run python chat.py [--model Qwen/Qwen3-4B]

Commands inside the chat:
    /steer on|off     enable/disable the steering hooks (default: off)
    /dose L N D       change a steer, e.g. /dose 14 8949 0.25 (replaces that layer's steer)
    /reset            clear conversation history
    /quit             exit

Anything else is sent to the model as a user message (history is kept).
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from steer import median_resid_norm, DEFAULT_STEERS


class Steerer:
    """Owns the steering hooks so they can be toggled and re-dosed live."""

    def __init__(self, model, tok, device, steers):
        self.model, self.tok, self.device = model, tok, device
        self.steers = dict(steers)  # layer_idx -> (neuron, dose)
        self.handles = []
        self.active = False

    def _install(self):
        for layer_idx, (neuron, dose) in self.steers.items():
            layer = self.model.model.layers[layer_idx]
            med = median_resid_norm(self.model, self.tok, layer_idx, self.device)
            dp = layer.mlp.down_proj
            col = dp.weight[:, neuron]
            scale = med / col.float().norm().item()
            vec = (dose * scale * col.float()).to(dp.weight.dtype)

            def hook(mod, args, out, vec=vec):
                return out + vec.to(out.device)

            self.handles.append(dp.register_forward_hook(hook))
            print(f"  [steer] L{layer_idx} N{neuron} dose {dose:+.3g} "
                  f"(scale {scale:.3f}, ||vec|| {vec.float().norm().item():.1f})")
        self.active = True

    def _remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []
        self.active = False

    def toggle(self, on):
        if on and not self.active:
            self._install()
        elif not on and self.active:
            self._remove()
        print(f"steering {'ON' if self.active else 'OFF'}")

    def set_dose(self, layer_idx, neuron, dose):
        self.steers[layer_idx] = (neuron, dose)
        if self.active:
            self._remove()
            self._install()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--max-new-tokens", type=int, default=512)
    args = p.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading {args.model} on {device} (bf16)...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model.to(device).eval()

    steerer = Steerer(model, tok, device,
                      {l: (n, d) for l, n, d in DEFAULT_STEERS})
    history = []

    print("\nChat ready. /steer on to enable steers, /quit to exit.\n")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line == "/quit":
            break
        if line == "/reset":
            history = []
            print("history cleared")
            continue
        if line.startswith("/steer"):
            arg = line.split(maxsplit=1)[1].lower() if " " in line else ""
            if arg in ("on", "off"):
                steerer.toggle(arg == "on")
            else:
                print(f"steering is {'ON' if steerer.active else 'OFF'}; usage: /steer on|off")
            continue
        if line.startswith("/dose"):
            try:
                _, l, n, d = line.split()
                steerer.set_dose(int(l), int(n), float(d))
            except ValueError:
                print("usage: /dose <layer> <neuron> <dose>")
            continue

        history.append({"role": "user", "content": line})
        text = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
        enc = tok(text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        reply = tok.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True)
        history.append({"role": "assistant", "content": reply})
        print(f"\nmodel> {reply}\n")

    steerer.toggle(False) if steerer.active else None


if __name__ == "__main__":
    main()
