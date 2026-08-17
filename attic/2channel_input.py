import torch
import torch.nn as nn
import torch.nn.functional as F

class CompleteRecoveryPipeline(nn.Module):
    def __init__(self):
        super().__init__()
        # Input has 2 channels (Real, Imaginary) instead of 1
        self.encoder_conv = nn.Conv2d(2, 64, kernel_size=3, padding=1)
        # ... [rest of your UNet layers here] ...
        self.decoder_output = nn.Conv2d(64, 2, kernel_size=3, padding=1)

    def forward(self, sparse_analytic_input):
        # input shape: [Batch, 2, Time, 128 Channels]
        # Outputs reconstructed Real and Imaginary components for all 128 channels
        return self.decoder_output(F.relu(self.encoder_conv(sparse_analytic_input)))


# ──── THE DOWNSTREAM TRAINING LOOP ────

def differentiable_beamformer(rf_data):
    """
    Simulated physical beamformer using pure PyTorch operations.
    Must be fully differentiable.
    """
    # [Your Delay-and-Sum math here using torch.gather or grid_sample]
    # For representation, we simulate a spatial transformation
    beamformed_image = torch.mean(rf_data, dim=-1) 
    return beamformed_image

# Inside your training loop:
# 1. Forward Pass through the 2-Channel Network
predicted_analytic_128ch = model(sparse_input_2ch)

# 2. Extract the Real component (or Magnitude) for the beamformer
predicted_rf = predicted_analytic_128ch[:, 0, :, :] 
ground_truth_rf = ground_truth_2ch[:, 0, :, :]

# 3. Pass both through the differentiable beamformer
image_pred = differentiable_beamformer(predicted_rf)
image_true = differentiable_beamformer(ground_truth_rf)

# 4. Joint Loss Function
loss_pixel = F.mse_loss(predicted_analytic_128ch, ground_truth_2ch) # Raw matching
loss_beam = F.mse_loss(image_pred, image_true)                     # Physical phase matching

total_loss = loss_pixel + (1.5 * loss_beam)
total_loss.backward() # Backpropagates through beamformer AND network



'''

                ┌─────────────────────────────┐
                │ Raw 1-Channel RF Data       │
                └──────────────┬──────────────┘
                               │
                      [ Hilbert Transform ]
                               │
               ┌───────────────┴───────────────┐
               ▼                               ▼
       ┌───────────────┐               ┌───────────────┐
       │ Real Part (I) │               │ Imag. Part (Q)│  <-- Hilbert Shift (96° Phase Offset)
       └───────┬───────┘               └───────┬───────┘
               │                               │
               └───────────────┬───────────────┘
                               ▼
            ┌─────────────────────────────────────┐
            │  2-Channel Input Tensor             │
            │  Shape: [Batch, 2, Time, Channels]  │
            └─────────────────────────────────────┘


'''