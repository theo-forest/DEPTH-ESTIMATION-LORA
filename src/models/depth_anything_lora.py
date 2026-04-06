"""
Depth Anything V2 model with LoRA adaptation
"""

import sys
import os
import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional, Dict, Any
from peft import LoraConfig, get_peft_model, TaskType, PeftModel


class DepthAnythingLoRA:
    """
    Wrapper for Depth Anything V2 model with LoRA adaptation.
    """
    
    def __init__(
        self,
        encoder: str = 'vitb',
        features: int = 128,
        out_channels: list = [96, 192, 384, 768],
        checkpoint_path: Optional[str] = None,
        lora_config: Optional[Dict[str, Any]] = None,
        depth_anything_repo_path: str = "Depth-Anything-V2",
        device: str = 'cuda'
    ):
        """
        Initialize Depth Anything V2 model with LoRA.
        
        Args:
            encoder: Encoder type ('vits', 'vitb', 'vitl', 'vitg')
            features: Number of features
            out_channels: Output channels for each stage
            checkpoint_path: Path to pretrained checkpoint
            lora_config: LoRA configuration dict
            depth_anything_repo_path: Path to Depth-Anything-V2 repository
            device: Device to load model on
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Add Depth-Anything-V2 to path
        self._add_depth_anything_to_path(depth_anything_repo_path)
        
        # Import after adding to path
        from depth_anything_v2.dpt import DepthAnythingV2
        
        # Create base model
        print(f"Loading Depth Anything V2 ({encoder})...")
        self.model = DepthAnythingV2(
            encoder=encoder,
            features=features,
            out_channels=out_channels
        )
        
        # Load pretrained weights
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"Loading checkpoint from {checkpoint_path}")
            state_dict = torch.load(checkpoint_path, map_location='cpu')
            self.model.load_state_dict(state_dict)
        else:
            print("⚠️  Warning: No checkpoint loaded, using random initialization")
        
        # Apply LoRA
        if lora_config:
            print("Applying LoRA adaptation...")
            self.model = self._apply_lora(self.model, lora_config)
            print("✅ LoRA applied successfully")
            self.print_trainable_parameters()
        
        # Move to device
        self.model = self.model.to(self.device)
        
    def _add_depth_anything_to_path(self, repo_path: str):
        """Add Depth-Anything-V2 repository to Python path"""
        if not os.path.exists(repo_path):
            raise FileNotFoundError(
                f"Depth-Anything-V2 repository not found at {repo_path}. "
                "Please clone it first: git clone https://github.com/DepthAnything/Depth-Anything-V2"
            )
        
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
            print(f"Added to PYTHONPATH: {repo_path}")
    
    def _apply_lora(self, model: nn.Module, lora_config: Dict[str, Any]) -> nn.Module:
        """
        Apply LoRA to the model using simple manual implementation.
        
        Args:
            model: Base model
            lora_config: LoRA configuration
            
        Returns:
            Model with LoRA applied
        """
        from .simple_lora import apply_lora_to_model
        
        # Apply LoRA to target modules
        model = apply_lora_to_model(
            model,
            target_modules=lora_config.get('target_modules', ['qkv', 'proj']),
            r=lora_config.get('r', 8),
            alpha=lora_config.get('alpha', 16),
            dropout=lora_config.get('dropout', 0.05)
        )
        
        return model
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            x: Input RGB image tensor (B, 3, H, W)
            
        Returns:
            Predicted depth map (B, 1, H, W)
        """
        # Depth Anything V2 returns a single depth map
        depth = self.model(x)
        
        # Ensure output has channel dimension
        if depth.dim() == 3:
            depth = depth.unsqueeze(1)
        
        return depth
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Allow calling the wrapper like a function"""
        return self.forward(x)
    
    def train(self):
        """Set model to training mode"""
        self.model.train()
    
    def eval(self):
        """Set model to evaluation mode"""
        self.model.eval()
    
    def parameters(self):
        """Get model parameters"""
        return self.model.parameters()
    
    def state_dict(self):
        """Get model state dict"""
        return self.model.state_dict()
    
    def load_state_dict(self, state_dict):
        """Load model state dict"""
        self.model.load_state_dict(state_dict)
    
    def to(self, device):
        """Move model to device"""
        self.device = device
        self.model = self.model.to(device)
        return self
    
    def print_trainable_parameters(self):
        """Print the number of trainable parameters"""
        from .simple_lora import count_parameters
        trainable_params, all_params = count_parameters(self.model)
        print(
            f"trainable params: {trainable_params:,} || "
            f"all params: {all_params:,} || "
            f"trainable%: {100 * trainable_params / all_params:.4f}"
        )
    
    def save_lora_weights(self, save_path: str):
        """
        Save only the LoRA adapter weights.
        
        Args:
            save_path: Path to save LoRA weights
        """
        from .simple_lora import LoRALayer
        
        # Extract LoRA weights
        lora_state_dict = {}
        for name, module in self.model.named_modules():
            if isinstance(module, LoRALayer):
                lora_state_dict[f"{name}.lora_A"] = module.lora_A
                lora_state_dict[f"{name}.lora_B"] = module.lora_B
        
        if lora_state_dict:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(lora_state_dict, save_path)
            print(f"💾 LoRA weights saved to {save_path} ({len(lora_state_dict)} layers)")
        else:
            print("⚠️  No LoRA layers found in model")
    
    def load_lora_weights(self, load_path: str):
        """
        Load LoRA adapter weights.
        
        Args:
            load_path: Path to load LoRA weights from
        """
        from peft import PeftModel
        
        if isinstance(self.model, PeftModel):
            print(f"Loading LoRA weights from {load_path}")
            # The model is already a PeftModel, just load the weights
            self.model.load_adapter(load_path)
        else:
            print("⚠️  Cannot load LoRA weights: model is not a PeftModel")


def create_model(config: Dict[str, Any], device: str = 'cuda') -> DepthAnythingLoRA:
    """
    Create Depth Anything LoRA model from configuration.
    
    Args:
        config: Configuration dictionary
        device: Device to load model on
        
    Returns:
        DepthAnythingLoRA model
    """
    model_config = config.get('model', {})
    lora_config = config.get('lora', {})
    
    return DepthAnythingLoRA(
        encoder=model_config.get('encoder', 'vitb'),
        features=model_config.get('features', 128),
        out_channels=model_config.get('out_channels', [96, 192, 384, 768]),
        checkpoint_path=model_config.get('checkpoint_path'),
        lora_config=lora_config,
        device=device
    )
