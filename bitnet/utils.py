import torch
from torch import nn
# Watch out for circular imports if you move this function into bitlinear.py
from bitnet.bitlinear import BitLinear, BitLinear158b 

def save_quantized_model(model: nn.Module, path: str):
    """
    Export BitLinear / BitLinear158b layers to quantized checkpoint:
      - weight_q : int8 (-1,+1) or (-1,0,+1)
      - beta_q   : float (fixed-point quantized scale)
      - bias_q   : float (fixed-point quantized bias)
    """
    export_sd = {}

    for name, module in model.named_modules():

        if isinstance(module, (BitLinear, BitLinear158b)):
            with torch.no_grad():

                # Beta quantization (fixed-point)
                beta_fp = module.weight.abs().mean().clamp(min=module.eps)
                beta_q = module.quantize_fixed(beta_fp)

                # Weight quantization (integer)
                if isinstance(module, BitLinear158b):
                    # ternary {-1,0,+1}
                    weight_q = (module.weight / beta_q).round().clamp(-1, 1)
                else:
                    # binary {-1,+1}
                    alpha = module.weight.mean()
                    weight_q = torch.sign(module.weight - alpha)

                weight_q = weight_q.to(torch.int8)

                # Bias quantization (fixed-point)
                bias_q = module.quantize_fixed(module.bias) if module.bias is not None else None

            # Save quantized buffers
            export_sd[name + ".weight_q"] = weight_q.cpu()
            export_sd[name + ".beta_q"] = beta_q.cpu()
            if bias_q is not None:
                export_sd[name + ".bias_q"] = bias_q.cpu()

            continue  # skip normal parameter saving for this module

        # Save other layers as usual (floating point)
        for pname, param in module.named_parameters(recurse=False):
            export_sd[name + "." + pname] = param.detach().cpu()

    torch.save(export_sd, path)
    print(f"✅ Quantized model exported to: {path}")


def load_quantized_model(model: nn.Module, path: str, device=None):
    """
    Load exported quantized checkpoint and overwrite model weights directly.

    If quantized tensors exist:
        weight = weight_q * beta_q
        bias   = bias_q

    Otherwise load normal parameters.
    """

    sd = torch.load(path, map_location=device)

    for name, module in model.named_modules():

        # --- Look for exported quantized keys ---
        key_wq   = name + ".weight_q"
        key_beta = name + ".beta_q"
        key_bq   = name + ".bias_q"

        # --- If this layer was quantized during export ---
        if key_wq in sd and key_beta in sd:

            # Reconstruct quantized float weight
            W_float = sd[key_wq].float() * sd[key_beta]

            # Overwrite module weight directly
            if hasattr(module, "weight") and module.weight is not None:
                module.weight.data.copy_(W_float.to(module.weight.device))

            # Overwrite bias directly
            if hasattr(module, "bias") and module.bias is not None and key_bq in sd:
                module.bias.data.copy_(sd[key_bq].to(module.bias.device))

            print(f"✅ Loaded quantized weights into {name}")
            continue  # skip normal parameter saving for this module

        # Load all other parameters as usual
        for pname, param in module.named_parameters(recurse=False):
            key = name + "." + pname

            if key in sd:
                param.data.copy_(sd[key].to(param.device))

    return model