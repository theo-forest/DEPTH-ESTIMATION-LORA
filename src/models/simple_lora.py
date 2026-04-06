"""
Simple LoRA implementation without PEFT for vision models
"""

import torch
import torch.nn as nn
import math


class LoRALayer(nn.Module):
    """
    LoRA layer that wraps a linear layer.
    """
    def __init__(self, original_layer, r=8, alpha=16, dropout=0.05):
        super().__init__()
        self.original_layer = original_layer
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        
        # Get dimensions
        in_features = original_layer.in_features
        out_features = original_layer.out_features
        
        # LoRA matrices
        self.lora_A = nn.Parameter(torch.zeros(in_features, r))
        self.lora_B = nn.Parameter(torch.zeros(r, out_features))
        self.dropout = nn.Dropout(dropout)
        
        # Initialize
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        
        # Freeze original layer
        for param in self.original_layer.parameters():
            param.requires_grad = False
    
    def forward(self, x):
        # Original forward
        result = self.original_layer(x)
        
        # LoRA forward
        lora_out = self.dropout(x) @ self.lora_A @ self.lora_B
        
        return result + lora_out * self.scaling


def apply_lora_to_model(model, target_modules=['qkv', 'proj'], r=8, alpha=16, dropout=0.05):
    """
    Apply LoRA to specific modules in the model.
    
    Args:
        model: The model to apply LoRA to
        target_modules: List of module names to target
        r: LoRA rank
        alpha: LoRA alpha
        dropout: Dropout rate
    
    Returns:
        Modified model with LoRA layers
    """
    # IMPORTANT: Freeze ALL parameters first
    print("  Freezing all model parameters...")
    for param in model.parameters():
        param.requires_grad = False
    
    # Then apply LoRA (which will unfreeze only LoRA params)
    for name, module in model.named_modules():
        # Check if this module should have LoRA applied
        if any(target in name for target in target_modules):
            if isinstance(module, nn.Linear):
                # Get parent module and attribute name
                *parent_names, attr_name = name.split('.')
                parent = model
                for pname in parent_names:
                    parent = getattr(parent, pname)
                
                # Replace with LoRA layer
                lora_layer = LoRALayer(module, r=r, alpha=alpha, dropout=dropout)
                setattr(parent, attr_name, lora_layer)
                print(f"  Applied LoRA to: {name}")
    
    return model


def count_parameters(model):
    """Count trainable and total parameters"""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
