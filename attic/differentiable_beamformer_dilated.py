import torch
import torch.nn as nn
import torch.nn.functional as F
#TODO
'''
In a real system, you cannot just choose any 96 channels out of 128. Your hardware has a fixed physical architecture 
(e.g., specific Multiplexer (MUX) topologies and 32-channel Analog Front End (AFE) blocks).

Your 128 channels are not one giant bucket. They are divided into four discrete 32-channel AFE hardware blocks:
Block 1: Channels 1 to 32
Block 2: Channels 33 to 64
Block 3: Channels 65 to 96
Block 4: Channels 97 to 128

Inside each block, the physical MUX switches dictate how many channels can be turned on. 
For example, a common hardware constraint for a 96-out-of-128 system is that every single 32-channel block 
must turn off exactly 8 channels (32 - 8 = 24 active channels per block, and 24 × 4 blocks = 96 total channels).


In the original code, the torch.topk function looked at all 128 channels at once and picked the top 96. 
If it wanted to, it could have turned off all 32 channels in Block 4 and left Blocks 1, 2, and 3 fully turned on. 
Your MUX hardware cannot physically do that.To "append constraints," we force the STE layer to look at each 32-channel AFE block 
individually and independently, picking the top 24 weights within each block.


class HardwareGroupedSTEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights, active_per_block=24):
        """
        weights shape: [1, 128] -> Broken into four [1, 32] blocks
        """
        ctx.save_for_backward(weights)
        binary_mask = torch.zeros_like(weights)
        
        # Split the 128 weights into four independent 32-channel AFE blocks
        blocks = torch.split(weights, 32, dim=-1)
        mask_blocks = []
        
        for block in blocks:
            # Create a blank mask for this specific 32-channel AFE hardware
            block_mask = torch.zeros_like(block)
            
            # Enforce the hardware constraint: Only pick the top 24 in THIS block
            _, topk_indices = torch.topk(block, k=active_per_block, dim=-1)
            block_mask.scatter_(dim=-1, index=topk_indices, value=1.0)
            
            mask_blocks.append(block_mask)
            
        # Stitch the blocks back together into a valid 128-channel physical mask
        binary_mask = torch.cat(mask_blocks, dim=-1)
        return binary_mask

    @staticmethod
    def backward(ctx, grad_output):
        # STE bypass remains the same
        return grad_output, None


'''



class DifferentiableLinearBeamformer(nn.Module):
    def __init__(self, num_channels=128, num_depth_samples=512, pitch=0.3e-3, c=1540, fs=40e6):
        """
        pitch: Distance between transducer elements (meters)
        c: Speed of sound (m/s)
        fs: Sampling frequency of your RF data (Hz)
        """
        super().__init__()
        self.num_channels = num_channels
        self.num_depth_samples = num_depth_samples
        self.fs = fs
        
        # 1. Precompute element lateral positions (x-coordinates)
        # Shape: [num_channels]
        x_elements = (torch.arange(num_channels) - (num_channels - 1) / 2.0) * pitch
        
        # 2. Precompute imaging grid coordinates (z = depth, x = lateral)
        # For simplicity, we assume an un-steered linear grid where a scanline matches each element
        z_coords = torch.arange(num_depth_samples) * (c / (2 * fs))  # Round-trip depth per sample
        
        # Create 2D grid matrices for fast lookup
        # Shape: [num_depth_samples, num_channels]
        self.register_buffer("z_grid", z_coords.unsqueeze(1).repeat(1, num_channels))
        self.register_buffer("x_grid", x_elements.unsqueeze(0).repeat(num_depth_samples, 1))
        self.register_buffer("x_elements", x_elements)
        
        # Constant conversion factor from time (seconds) to matrix index
        self.c = c

    def forward(self, rf_data):
        """
        rf_data shape: [Batch, 1, Time, Channels] -> e.g., [B, 1, 512, 128]
        """
        B, C, T, N = rf_data.shape
        device = rf_data.device
        
        # Compute distances from every element to every image pixel coordinate
        # Distance = sqrt(z^2 + (x_pixel - x_element)^2)
        # Using broadcasting to get shape: [Depth, Pixels/Scanlines, Channels]
        z2 = self.z_grid.unsqueeze(2) ** 2
        dx2 = (self.x_grid.unsqueeze(2) - self.x_elements.view(1, 1, -1)) ** 2
        distances = torch.sqrt(z2 + dx2)
        
        # Convert distances into time delays, then convert time delays into sample indices
        time_delays = (self.z_grid.unsqueeze(2) + distances) / self.c  # Total time (transmit + receive)
        sample_indices = time_delays * self.fs
        
        # Normalize indices between -1 and 1 to use PyTorch's grid_sample function
        # This makes the mapping 100% differentiable!
        normalized_t = (sample_indices / (T - 1)) * 2.0 - 1.0
        
        # Create a coordinate grid for grid_sample
        # For each pixel, we need to know where to pull data from the RF matrix
        # x_grid_sample maps to the channel axis, y_grid_sample maps to the normalized time index
        x_grid_sample = (torch.arange(N, device=device) / (N - 1)) * 2.0 - 1.0
        x_grid_sample = x_grid_sample.view(1, 1, N, 1).repeat(B, T, 1, 1)
        
        y_grid_sample = normalized_t.unsqueeze(0).repeat(B, 1, 1, 1)
        grid = torch.cat([x_grid_sample, y_grid_sample], dim=-1) # Shape: [B, T, N, 2]
        
        # Differentiable interpolation/sampling of delayed wave values
        delayed_rf = F.grid_sample(rf_data, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        
        # Channel-summation step (Sum across the Channel dimension)
        beamformed_image = torch.sum(delayed_rf, dim=-1)
        
        return beamformed_image  # Shape: [Batch, 1, Time/Depth]



class DilatedWavefrontBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        # Layer 1: Look at immediately adjacent samples (local time oscillation)
        self.local_conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, dilation=1)
        
        # Layer 2: Skip 1 channel to look across minor 1-out-of-4 gaps
        self.mid_conv = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=2, dilation=2)
        
        # Layer 3: Skip 3 channels to easily look across wide chunks of missing elements
        self.wide_conv = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=4, dilation=4)
        
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = F.relu(self.local_conv(x))
        x = F.relu(self.mid_conv(x))
        x = F.relu(self.wide_conv(x))
        return self.bn(x)


# Example integration within a lightweight channel recovery model
class DilatedRecoveryNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # Input channel dim = 2 (Real, Imaginary analytic streams)
        self.initial_layer = nn.Conv2d(2, 32, kernel_size=3, padding=1)
        
        # Core feature extractor uses our wide-view dilation blocks
        self.dilated_block1 = DilatedWavefrontBlock(32, 64)
        self.dilated_block2 = DilatedWavefrontBlock(64, 64)
        
        # Final reconstruction maps back down to 128 channels (Real, Imag)
        self.final_layer = nn.Conv2d(64, 2, kernel_size=3, padding=1)

    def forward(self, sparse_128ch_input):
        x = F.relu(self.initial_layer(sparse_128ch_input))
        x = self.dilated_block1(x)
        x = self.dilated_block2(x)
        reconstructed_rf = self.final_layer(x)
        
        # Residual connection: add the known input channels directly back to the output
        return reconstructed_rf + sparse_128ch_input





'''
1. The Differentiable Beamformer (Linear Array Logic)
A beamformer works by calculating the exact time-of-flight distance from a virtual focal point back to 
each individual transducer element, applying that calculated time delay to the data, and summing the channels 
together.By writing this math entirely with standard PyTorch tensor operations, the network can calculate gradients 
directly through the physical beamforming process.
2. How to Use It in Your Training Loop
Inside your training loop, you'll sandwich this beamformer right between your ground-truth data and your reconstruction 
network.
1. Ground Truth Data: Feed your ideal, fully-sampled 128-channel ground truth data into the beamformer.
2. Reconstruction Network: Pass the beamformed output into your reconstruction network.3. Calculate Loss: Compare the 
network's final output to the original 128-channel ground truth.4. Backpropagate: When you call loss.backward(), the 
gradients flow through the beamformer AND your reconstruction network.
3. Important Notes
The beamformer must be fully differentiable. This means every single tensor operation must be supported by PyTorch's autograd 
system.The beamformer works on 1-channel RF data (real or complex). You'll need to convert your 2-channel input (real+imag) 
into 1-channel before feeding it into the beamformer.The beamformer assumes a linear array. If you have a curved array, you'll need to adjust the math slightly.


When 32 channels are missing out of 128, you have large "blind spots" in your matrix. A standard 3x3 convolution 
can only look at 1 neighboring channel to its left and right. It cannot see across the missing data gap.Dilated 
Convolutions expand the kernel’s field of view by skipping spaces inside the filter weights. A dilation rate of 4 allows a 
3x3 filter to span a massive 9-channel wide layout without adding any extra mathematical parameters.
Standard Convolution (Dilation = 1):  [■][■][■]      <-- Sees 3 adjacent channels
Dilated Convolution  (Dilation = 4):  [■][ ][ ][ ][■][ ][ ][ ][■] <-- Spans 9 channels wide!
'''


