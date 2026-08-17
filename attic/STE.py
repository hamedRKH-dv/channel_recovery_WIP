import torch
import torch.nn as nn

class STEMaskFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights, num_active_channels):
        """
        Forward pass: Generates a hard binary mask (1s and 0s)
        based on the top-K highest continuous weights.
        """
        # Save continuous weights for the backward pass if needed
        ctx.save_for_backward(weights)
        
        # Create a blank zero tensor matching the weights shape
        binary_mask = torch.zeros_like(weights)
        
        # Find the indices of the highest weights (top K channels)
        # weights shape: [1, 128] or [channels]
        _, topk_indices = torch.topk(weights, k=num_active_channels, dim=-1)
        
        # Set the selected hardware channels to 1.0 (Active)
        binary_mask.scatter_(dim=-1, index=topk_indices, value=1.0)
        
        return binary_mask

    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass: The Straight-Through Estimator trick.
        We completely bypass the derivative of the top-k thresholding
        and pass the incoming gradient straight back to the continuous weights.
        """
        # The gradient of a step/threshold function is mathematically 0.
        # STE overrides this by copying the incoming gradient directly.
        return grad_output, None


class SoftwareSimulationMaskLayer(nn.Module):
    def __init__(self, total_channels=128, active_channels=96): # Set to 96
        super().__init__()
        self.total_channels = total_channels
        self.active_channels = active_channels
        self.mask_weights = nn.Parameter(torch.randn(1, total_channels))

    def forward(self, full_rf_data):
        """
        Input shape: [Batch, 1, Time, 128] <-- Added a channel/feature dimension for CNN
        """
        # 1. Generate the mask using your STE function
        hard_mask = STEMaskFunction.apply(self.mask_weights, self.active_channels)
        
        # 2. Reshape to [1, 1, 1, 128] to match CNN dimensions
        broadcast_mask = hard_mask.unsqueeze(1).unsqueeze(1)
        
        # 3. Artificially delete 32 channels by multiplying by zero
        sampled_rf_data = full_rf_data * broadcast_mask
        
        return sampled_rf_data, hard_mask

# ──── HOW TO HOOK IT UP TO A RECONSTRUCTION NETWORK ────

class ChannelRecoveryNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Your simulation mask layer
        self.mask_layer = SoftwareSimulationMaskLayer(total_channels=128, active_channels=96)
        
        # Simple CNN reconstruction network (Example)
        # It takes 128 channels (with 32 zeroed out) and outputs 128 recovered channels
        self.reconstruct = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 1, kernel_size=3, padding=1) # Reconstructed 128 channels
        )

    def forward(self, full_128ch_ground_truth):
        # 1. Hide 32 channels in software
        sparse_input, hard_mask = self.mask_layer(full_128ch_ground_truth)
        
        # 2. Pass the zero-filled matrix into the CNN to paint the missing data back
        reconstructed_output = self.reconstruct(sparse_input)
        
        return reconstructed_output, hard_mask


class HardwareConstrainedMaskLayer(nn.Module):
    def __init__(self, total_channels=128, active_channels=64):
        super().__init__()
        self.total_channels = total_channels
        self.active_channels = active_channels
        
        # Continuous weights that the optimizer (e.g., Adam) will update.
        # Initialized randomly. High values mean "turn channel ON".
        self.mask_weights = nn.Parameter(torch.randn(1, total_channels))

    def forward(self, full_rf_data):
        """
        Input shape: [Batch, Time/Depth, 128 Channels]
        """
        # 1. Generate the hard binary mask using the STE function
        # shape: [1, 128]
        hard_mask = STEMaskFunction.apply(self.mask_weights, self.active_channels)
        
        # 2. Reshape/broadcast the mask to match your RF data matrix
        # shape changes from [1, 128] to [1, 1, 128] for element-wise multiplication
        broadcast_mask = hard_mask.unsqueeze(1)
        
        # 3. Simulate hardware sub-sampling (zeroing out unselected channels)
        sampled_rf_data = full_rf_data * broadcast_mask
        
        return sampled_rf_data, hard_mask




'''



💡 How to Use and Train This in Your CaseWhen you build your end-to-end network, 
you will sandwich this layer right between your ground-truth data and your reconstruction network.

1. The Step-by-Step Training LoopInitialize the Mask: Instantiate HardwareConstrainedMaskLayer(total_channels=128, active_channels=64) 
(or set active_channels=96).Forward Pass: Feed your ideal, fully-sampled 128-channel ground truth training data into the mask layer. 
The layer automatically blanks out 64 (or 32) channels, simulating what your sparse MUX hardware would capture.Reconstruct: Pass that sparse 128-channel
 tensor into your Pixel-Shuffle U-Net to recover the full array.Calculate Loss: Compare the network's final output to the original 128-channel
 ground truth.Backpropagate: When you call loss.backward(), the gradients flow through the U-Net, hit the binary mask, pass straight through it
  via the STE, and update self.mask_weights.2. Extracting Your Final Hardware BlueprintDuring training, the continuous mask_weights values will
   constantly shift up and down as the network tests different spatial combinations. Over many epochs, the weights settle on the absolute best 
   physical layout.Once training is complete, you freeze the model and extract the final mask:



# Evaluate the model to find your final layout
model.eval()
with torch.no_grad():
    # Run the forward pass once to get the final hard mask
    _, final_hardware_mask = model.mask_layer(sample_input)
    
    # Print the array of 1s and 0s
    print(final_hardware_mask.squeeze().cpu().numpy())



If you try to train an interpolation network on a fixed, uniform layout (like taking every 2nd or 4th channel),
 the network is fighting a losing mathematical battle. Uniform subsampling introduces severe, structured spatial
  aliasing (grating lobes). The network struggles to interpolate because the input data contains fundamental 
  geometric ambiguities.By using the Straight-Through Estimator (STE), you turn the mask layout into a trainable 
  parameter.The Mask helps the Interpolation: The STE actively searches for a non-uniform, pseudo-random channel layout. 
  This layout turns coherent aliasing artifacts into incoherent, white-noise-like structures. Neural networks are incredibly 
  good at filtering out unstructured noise, which makes the interpolation network's job significantly easier and much more 
  accurate.The Interpolation helps the Mask: The network tells the mask layer, "Hey, if you sample channels 4, 12, and 19, 
  my convolutions can reconstruct the wavefield with much lower error than if you sample channels 5, 11, and 20."


'''