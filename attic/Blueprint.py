import torch
import torch.nn as nn
import torch.nn.functional as F

# === STAGE 1: STE MASK GENERATION ===
class STEMaskFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights, num_active_channels):
        ctx.save_for_backward(weights)
        binary_mask = torch.zeros_like(weights)
        _, topk_indices = torch.topk(weights, k=num_active_channels, dim=-1)
        binary_mask.scatter_(dim=-1, index=topk_indices, value=1.0)
        return binary_mask

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None

class JointlyOptimizedMaskLayer(nn.Module):
    def __init__(self, total_channels=128, active_channels=96):
        super().__init__()
        self.total_channels = total_channels
        self.active_channels = active_channels
        self.mask_weights = nn.Parameter(torch.randn(1, total_channels))

    def forward(self, full_rf_data):
        # Input shape: [B, 2, T, 128]
        hard_mask = STEMaskFunction.apply(self.mask_weights, self.active_channels)
        broadcast_mask = hard_mask.unsqueeze(1).unsqueeze(1) # Match [B, 2, T, 128]
        return full_rf_data * broadcast_mask, hard_mask

# === STAGE 2: RECONSTRUCTION NETWORK WITH PIXEL-SHUFFLE ===
class DilatedWavefrontBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, dilation=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=2, dilation=2)
        self.conv3 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=4, dilation=4)
    def forward(self, x):
        return F.relu(self.conv3(F.relu(self.conv2(F.relu(self.conv1(x))))))

class ReceiverChannelRecoveryNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.mask_layer = JointlyOptimizedMaskLayer(total_channels=128, active_channels=96)
        
        # Encoder: Condenses the 128 channels down to 32 tracks
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=(3, 5), stride=(1, 2), padding=(1, 2)), # 128 -> 64
            DilatedWavefrontBlock(32, 64),
            nn.Conv2d(64, 128, kernel_size=(3, 5), stride=(1, 2), padding=(1, 2)) # 64 -> 32
        )
        
        # Decoder Engine: Expands feature maps to prepare for Pixel-Shuffle
        # We need an output feature depth of 8 because Pixel-Shuffle consumes factor of 4,
        # and we must return to a 2-channel output (Real, Imag) -> 2 ch * 4 factor = 8 feature maps.
        self.decoder_conv = nn.Sequential(
            DilatedWavefrontBlock(128, 64),
            nn.Conv2d(64, 8, kernel_size=3, padding=1) 
        )
        # Pixel-Shuffle factor 4 along the channel axis (dim 3)
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor=(1, 4))

    def forward(self, full_128ch_ground_truth):
        # 1. Simulate physical mask constraints via STE
        sparse_input, hard_mask = self.mask_layer(full_128ch_ground_truth)
        
        # 2. Compress to 32 tracks
        feat = self.encoder(sparse_input)
        
        # 3. Expand feature depth to 8 channels over 32 tracks
        expanded_feat = self.decoder_conv(feat)
        
        # 4. Pixel-Shuffle interleaving: Shuffles [B, 8, T, 32] -> [B, 2, T, 128]
        reconstructed_rf = self.pixel_shuffle(expanded_feat)
        
        # 5. Long residual connection to preserve original sampled channels exactly
        final_output = reconstructed_rf + sparse_input
        
        return final_output, hard_mask


'''

[Full 128-Ch Analytic GT] ──► [STE Mask Layer (Keeps 96)] ──► [Sparse 128-Ch Tensor (32 Zero-Cols)]
                                                                      │
                                                                      ▼
[Full 128-Ch Reconstructed] ◄── [Pixel-Shuffle (1x4)] ◄── [Encoder-Decoder (Convolves down to 32)]


A. Joint Optimization via Straight-Through Estimator (STE)
The Layer: 
HardwareConstrainedMaskLayer wraps a continuous parameter vector mask_weights of shape [1, 128].
Forward Pass: Pass mask_weights through a torch.autograd.Function that uses a torch.topk thresholding 
function to create a hard binary mask containing exactly 
ninety-six 1.0s and thirty-two 0.0s. Multiply this mask element-wise with the 128-channel ground-truth input to intentionally 
zero out 32 channels.Backward Pass: Treat the thresholding function as an identity operation during backpropagation. 
The gradients must pass straight through unchanged (grad_output) to update the underlying continuous mask_weights. 
This co-optimizes mask selection alongside the reconstruction network.


B. Pixel-Shuffle Spatial Interleaving Mechanics

The Shuffle (Interleaving): An nn.PixelShuffle(upscale_factor=(1, 4)) layer executes a mathematical, zero-FLOP memory reorganization. 
It reads a vertical slice across the 4 feature maps and interleaves them side-by-side into a single 128-wide row:
Feature Map 1 \(\rightarrow \) Channel 1 (Populating an original active slot)
Feature Map 2 \(\rightarrow \) Channel 2 (Overwriting a missing zero-slot with custom-calculated phase details)
Feature Map 3 \(\rightarrow \) Channel 3 (Overwriting a missing zero-slot)
Feature Map 4 \(\rightarrow \) Channel 4 (Populating the next active slot)



 6. Next Steps for Prompt CustomizationWhen you feed this blueprint context into an LLM code generator, 
 you can explicitly request variations by asking:"Modify the DifferentiableLinearBeamformer block to handle a 
 phased array (sector scan) instead of a linear grid.""Adapt the U-Net architecture to include complex-valued 
 activation functions (like ComplexReLU) instead of dual real/imaginary channels."Would you like to build out 
 the training loop validation metrics (like Structural Similarity Index / SSIM) for the RF data matrices, or 
 append specific channel layout constraints to the STE layer?