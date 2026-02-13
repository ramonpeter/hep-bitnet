import torch
import torch.nn.functional as F
from torch import Tensor, nn
from typing import Optional

from .vblinear import VBLinear


class BitLinear(nn.Linear):
    """
    BitLinear is a custom linear layer that performs quantization of weights and activations

    Args:
        in_features (int): Number of input features.
        out_features (int): Number of output features.
        bias (bool, optional): If set to False, the layer will not learn an additive bias. Default is True.
        b (int, optional): Number of bits for quantizatio. Defaults to 8.
        frac_bits (int, optional): Fractional bits for Q1.n fixed-point quantization [1, 16]. Default to None, using floating-point scales.
        quant_export (bool, optional): If True, state_dict exports int8 weights + scales instead of float weights. Defaults to False.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        b: int = 8,
        frac_bits: Optional[int] = None,
        quant_export: bool = False,
    ):
        super().__init__(in_features, out_features, bias)
        self.eps = 1e-8
        self.device = self.weight.device
        self.dtype = self.weight.dtype

        # Quantiziation and dequantization
        self.Q_b = 2 ** (b - 1) - 1.0
        self.beta = torch.tensor(0.0, device=self.device, dtype=self.dtype)
        self.gamma = torch.tensor(0.0, device=self.device, dtype=self.dtype)

        # Check for fixed-point quantization 
        if frac_bits is not None:
            # Ensure the user provided an integer
            if not isinstance(frac_bits, int):
                raise TypeError(
                    f"frac_bits must be an integer, got {type(frac_bits).__name__}"
                )
            # Ensure the value is within a meaningful hardware range
            if not (1 <= frac_bits <= 16):
                raise ValueError(
                    f"frac_bits must be in [1, 16], got {frac_bits}"
                )
            # Store fractional bits for fixed-point quantization
            self.frac_bits = frac_bits
            self.scale = 2.0 ** -self.frac_bits
            self.max_val = (2 ** self.frac_bits - 1) * self.scale
            # # Optional: conservative quantization mode against overflow
            # max_val = ((2 ** (self.frac_bits - 1)) - 1) * scale
        else:
            # No fixed-point quantization requested
            self.frac_bits = None

        # Flag to control whether to export quantized values in state_dict
        self.quant_export = quant_export

        # Placeholders for quantized parameters to be saved during export
        self.int_weight = None
        self.bias_q = None
        
    def quantize_fixed(self, x: Tensor) -> Tensor:
        """Symmetric fixed-point quantization in range [-1, max_val]."""
        q = torch.round(x / self.scale) * self.scale
        return q.clamp(-self.max_val - self.scale, self.max_val)

    def quantize_weights(self, w: Tensor) -> Tensor:
        """
        Quantizes the weights using the absmean quantization function.

        Returns:
            Tensor: Quantized weight tensor.
        """
        alpha = w.mean()
        self.beta = w.abs().mean().clamp_(min=self.eps)
        if self.frac_bits is not None:
            self.beta = self.quantize_fixed(self.beta)
        quantized_weight = torch.sign(w - alpha)

        # Update quantized weight for export
        self.int_weight = quantized_weight.to(torch.int8)

        return quantized_weight * self.beta

    def quantize_activations(self, x: Tensor) -> Tensor:
        """
        Quantizes the activations of the layer.

        Args:
            x (Tensor): Input tensor.
            b (int, optional): Number of bits for quantization. Default is 8.

        Returns:
            Tensor: Quantized activations tensor.
        """
        self.gamma = self.Q_b / x.abs().max(dim=-1, keepdim=True).values.clamp_(
            min=self.eps
        )
        quantized_x = (x * self.gamma).round().clamp_(-(self.Q_b + 1), self.Q_b)

        return quantized_x / self.gamma

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of the BitLinear layer.

        Args:
            x (Tensor): Input tensor.

        Returns:
            Tensor: Output tensor.
        """
        # weight tensor with shape (in_features, out_features)
        w = self.weight

        # Quantize weights
        w_quant = w + (self.quantize_weights(w) - w).detach()

        # Quantize input
        x_quant = x + (self.quantize_activations(x) - x).detach()
        
        # Quantize bias if fixed-point quantization is enabled and bias exists
        if self.frac_bits is not None and self.bias is not None:
            self.bias_q = self.quantize_fixed(self.bias)
            b_quant = self.bias + (self.bias_q - self.bias).detach()
        else:
            b_quant = self.bias 

        # Perform linear transformation
        output = F.linear(x_quant, w_quant, b_quant)

        # Return dequantized output
        return output

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        """
        Overrides PyTorch's default parameter serialization when quant_export=True.

        Args:
            destination (dict): Shared state dict passed by PyTorch recursion
            prefix (str): Module name prefix (e.g., "layer1.")
            keep_vars (bool): If True, preserve autograd graph; if False, detach tensors before saving.

        Saved format:
            quant_export=True:  int_weight (int8), beta_scale (float), bias (float)
            quant_export=False: weight (float), bias (float)

        Compatible with: torch.save(model.state_dict(), path)
        """

        if self.quant_export and self.int_weight is not None:
            # Store tensors respecting keep_vars (autograd preservation vs detached copies)
            destination[prefix + "int_weight"] = self.int_weight if keep_vars else self.int_weight.detach()
            destination[prefix + "beta_scale"] = self.beta if keep_vars else self.beta.detach().cpu()
            if self.bias is not None:
                # Use quantized bias if fixed-point quantization is enabled, otherwise use float bias
                bias = self.bias_q if self.frac_bits else self.bias
                destination[prefix + "bias"] = bias if keep_vars else bias.detach().cpu()
        else:
            # Default behavior: save float weight/bias
            super()._save_to_state_dict(destination, prefix, keep_vars)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs
    ):
        """
        Custom deserialization for quantized state dictionary loading.
        
        Supported formats:
            Quantized: int_weight (int8), beta_scale (float), bias (float)→ reconstructs float weight
            Float fallback: weight (float), bias (float)
        
        Args:
            state_dict (dict): Checkpoint state dict
            prefix (str): Module name prefix
            local_metadata (dict): Module metadata
            strict (bool): Strict loading mode
            missing_keys (list): List of missing keys
            unexpected_keys (list): List of unexpected keys  
            error_msgs (list): Error message list

        Compatible with: model.load_state_dict(torch.load(path, map_location=device), strict=False)
        """

        # Quantized key names
        key_wq   = prefix + "int_weight"
        key_beta = prefix + "beta_scale"

        # Standard float key names
        key_w    = prefix + "weight"

        # Look for quantized keys
        if key_wq in state_dict and key_beta in state_dict:

            # Reconstruct float weight = int8 * beta
            W_float = state_dict[key_wq].float() * state_dict[key_beta]

            # Copy into real module weight tensor
            self.weight.data.copy_(W_float.to(self.weight.device))

            # Remove loaded keys from missing_keys to prevent false missing key errors
            if key_w in missing_keys:
                missing_keys.remove(key_w)

            return  

        # If quantized keys are not found, fallback to default loading (float)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs
        )
    

class BitLinear158b(BitLinear):
    """
    BitLinear158b layer allowing for tertiar weights (-1,0,1). Rest is keeped
    as in BitLinear

    Args:
        in_features (int): Number of input features.
        out_features (int): Number of output features.
        bias (bool, optional): If set to False, the layer will not learn an additive bias. Default is True.
        b (int, optional): Number of bits for quantizatio. Defaults to 8.
        frac_bits (int, optional): Fractional bits for Q1.n fixed-point quantization [1, 16]. Default to None, using floating-point scales.
        quant_export (bool, optional): If True, state_dict exports int8 weights + scales instead of float weights. Defaults to False.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        b: int = 8,
        frac_bits: Optional[int] = None,
        quant_export: bool = False,
    ):
        super().__init__(in_features, out_features, bias, b, frac_bits, quant_export)

    def quantize_weights(self, w: Tensor):
        """
        Quantizes the weights using the absmean quantization function.

        Returns:
            Tensor: Quantized weight tensor.
        """
        self.beta = w.abs().mean().clamp_(min=self.eps)
        if self.frac_bits is not None:
            self.beta = self.quantize_fixed(self.beta)
        quantized_weight = (w / self.beta).round().clamp_(-1, 1)

        # Update quantized weight for export
        self.int_weight = quantized_weight.to(torch.int8)

        return quantized_weight * self.beta


class VBBitLinear(VBLinear):
    """
    Bayesian version of the BitLinear layer

    Args:
        in_features (int): Number of input features.
        out_features (int): Number of output features.
        bias (bool, optional): If set to False, the layer will not learn an additive bias. Default is True.
        b (int, optional): Number of bits for quantizatio. Defaults to 8.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        b: int = 8,
    ):
        super().__init__(in_features, out_features, bias)
        self.eps = 1e-8
        self.device = self.weight.device
        self.dtype = self.weight.dtype

        # Quantiziation and dequantization
        self.Q_b = 2 ** (b - 1) - 1.0
        self.beta = torch.tensor(0.0, device=self.device, dtype=self.dtype)
        self.gamma = torch.tensor(0.0, device=self.device, dtype=self.dtype)

    def quantize_weights(self, w: Tensor) -> Tensor:
        """
        Quantizes the weights using the absmean quantization function.

        Returns:
            Tensor: Quantized weight tensor.
        """
        alpha = w.mean()
        self.beta = w.abs().mean().clamp_(min=self.eps)
        quantized_weight = torch.sign(w - alpha)

        return quantized_weight * self.beta

    def quantize_activations(self, x: Tensor) -> Tensor:
        """
        Quantizes the activations of the layer.

        Args:
            x (Tensor): Input tensor.
            b (int, optional): Number of bits for quantization. Default is 8.

        Returns:
            Tensor: Quantized activations tensor.
        """
        self.gamma = self.Q_b / x.abs().max(dim=-1, keepdim=True).values.clamp_(
            min=self.eps
        )
        quantized_x = (x * self.gamma).round().clamp_(-(self.Q_b + 1), self.Q_b)

        return quantized_x / self.gamma

    def forward(self, inpt):
        if self.resample:
            self.random = torch.randn_like(self.logsig2_w)
        s2_w = self.logsig2_w.exp()
        weight = self.mu_w + s2_w.sqrt() * self.random
        return nn.functional.linear(inpt, weight, self.bias)  # + 1e-8

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of the BitLinear layer.

        Args:
            x (Tensor): Input tensor.

        Returns:
            Tensor: Output tensor.
        """
        # Quantize input
        x_quant = x + (self.quantize_activations(x) - x).detach()

        if self.map:
            # Quantize mean weights only
            mu_w = self.mu_w
            mu_quant = mu_w + (self.quantize_weights(mu_w) - mu_w).detach()
            return F.linear(x_quant, mu_quant, self.bias)

        logsig2_w = self.logsig2_w.clamp(-11, 11)
        s2_w = logsig2_w.exp()

        if self.random is None:
            self.random = torch.randn_like(self.logsig2_w)

        # Quantize full weight
        w = self.mu_w + s2_w.sqrt() * self.random
        w_quant = w + (self.quantize_weights(w) - w).detach()

        # Perform linear transformation
        output = F.linear(x_quant, w_quant, self.bias) + 1e-8

        # Return dequantized output
        return output


class VBBitLinear158b(VBBitLinear):
    """
    Bayesian version of BitLinear158b layer

    Args:
        in_features (int): Number of input features.
        out_features (int): Number of output features.
        bias (bool, optional): If set to False, the layer will not learn an additive bias. Default is True.
        b (int, optional): Number of bits for quantizatio. Defaults to 8.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        b: int = 8,
    ):
        super().__init__(in_features, out_features, bias, b)

    def quantize_weights(self, w: Tensor):
        """
        Quantizes the weights using the absmean quantization function.

        Returns:
            Tensor: Quantized weight tensor.
        """
        self.beta = w.abs().mean().clamp_(min=self.eps)
        quantized_weight = (w / self.beta).round().clamp_(-1, 1)

        return quantized_weight * self.beta
