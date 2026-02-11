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
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        b: int = 8,
        fixed_point_frac_bits: Optional[int] = None,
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
        if fixed_point_frac_bits is not None:
            # Ensure the user provided an integer
            if not isinstance(fixed_point_frac_bits, int):
                raise TypeError(
                    f"fixed_point_frac_bits must be an integer, got {type(fixed_point_frac_bits).__name__}"
                )
            # Ensure the value is within a meaningful hardware range
            if not (1 <= fixed_point_frac_bits <= 16):
                raise ValueError(
                    f"fixed_point_frac_bits must be in [1, 16], got {fixed_point_frac_bits}"
                )
            # Store fractional bits for fixed-point quantization
            self.frac_bits = fixed_point_frac_bits
            self.scale = 2.0 ** -self.frac_bits
            self.max_val = (2 ** self.frac_bits - 1) * self.scale
            # # Optional: conservative quantization mode against overflow
            # max_val = ((2 ** (self.frac_bits - 1)) - 1) * scale

            # # Optional: Store buffers for fixed-point quantization values 
            # self.register_buffer("weight_q", None) 
            # self.register_buffer("beta_q", None) 
            # self.register_buffer("bias_q", None)
        else:
            # No fixed-point quantization requested
            self.frac_bits = None

        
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

        # # Optional: Update quantized weight and beta buffers for fixed-point quantization
        # self.weight_q = quantized_weight.to(torch.int8)
        # self.beta_q = self.beta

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
    

class BitLinear158b(BitLinear):
    """
    BitLinear158b layer allowing for tertiar weights (-1,0,1). Rest is keeped
    as in BitLinear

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
        fixed_point_frac_bits: Optional[int] = None,
    ):
        super().__init__(in_features, out_features, bias, b, fixed_point_frac_bits)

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
