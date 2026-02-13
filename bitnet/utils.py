import torch
from torch import nn

def load_quantized_to_dense(model: nn.Module, path: str, device=None):
    """
    Convert quantized checkpoint to dense float weights for standard PyTorch models.
    
    Reconstructs weight = int_weight * beta_scale for BitLinear/BitLinear158b layers.
    Supports mixed quantized/float checkpoints and standard nn.Linear layers.
    
    Args:
        model (nn.Module): Target model (typically nn.Linear layers)
        path (str): Path to quantized checkpoint
        device: Device for loading tensors (default: preserve original)
    
    Returns:
        nn.Module: Model with reconstructed dense float weights
    """
    sd = torch.load(path, map_location=device)
    
    for name, module in model.named_modules():
        # Check for BitLinear quantized export format
        key_int_weight = f"{name}.int_weight"
        key_beta_scale = f"{name}.beta_scale"
        
        # Reconstruct quantized weight if present
        if key_int_weight in sd and key_beta_scale in sd:
            # Dequantize: weight = int_weight * beta_scale
            int_weight = sd[key_int_weight].float()
            beta_scale = sd[key_beta_scale]
            W_dense = int_weight * beta_scale
            
            # Overwrite target layer weight
            if hasattr(module, "weight") and module.weight is not None:
                module.weight.data.copy_(W_dense.to(module.weight.device))
                print(f"✅ Dequantized {name}: int_weight * beta_scale → dense float")
            continue  # Skip standard param loading for this module
        
        # Load standard parameters (nn.Linear, other layers)
        for param_name, param in module.named_parameters(recurse=False):
            key = f"{name}.{param_name}"
            if key in sd:
                param.data.copy_(sd[key].to(param.device))
    
    return model