'''

Coherence Factor (CF) and Short-Lag Spatial Coherence (SLSC).1. Mathematical FormulationBoth metrics operate along the channel dimension (N)
 for every individual depth/time sample (t) and scanline (x).Coherence Factor (CF)CF is the ratio of coherent energy to total incoherent energy.
 It ranges strictly between 0 and 1:\(CF(x,t)=\frac{\left|\sum _{i=1}^{N}S_{i}(x,t)\right|{}^{2}}{N\sum _{i=1}^{N}\left|S_{i}(x,t)\right|{}^{2}}\)
 Perfect Phase Alignment: Channels add up constructively. The numerator matches the denominator, resulting in CF = 1.Grating Lobes / Phase Mismatch
 : Channels cancel out destructively. The numerator drops drastically, resulting in CF → 0.Short-Lag Spatial Coherence (SLSC)SLSC computes the average
  normalized cross-correlation between pairs of channels separated by a small distance or "lag" (m). It isolates and measures local wavefront 
  continuity:\(R(m)=\frac{1}{N-m}\sum _{i=1}^{N-m}\frac{\sum _{t}S_{i}(t)\cdot S_{i+m}(t)}{\sqrt{\sum _{t}S_{i}^{2}(t)\cdot \sum _{t}S_{i+m}^{2}(t)}}\)\(SLSC=\sum _{m=1}^{M}R(m)\)
  Why it works: Grating lobes instantly break the high correlation between immediate neighboring channels (m=1, 2, 3), causing SLSC values to plummet.

  2. Differentiable PyTorch ImplementationThis
 module assumes your input tensor shape is (Batch, Channels, Time). It natively handles complex IQ data represented as separate Real and 
 Imaginary components (or channels stacked into a 4D tensor).

'''



import torch
import torch.nn as nn
import torch.nn.functional as F

class CoherenceLoss(nn.Module):
    def __init__(self, slsc_lag_value=4, eps=1e-8):
        super(CoherenceLoss, self).__init__()
        self.max_lag = slsc_lag_value
        self.eps = eps

    def compute_cf(self, iq_tensor):
        """
        Computes the Coherence Factor (CF) map.
        Input shape: (B, C, T) where C = 128 channels, T = Time/Depth samples
        Supports complex values via PyTorch's native complex type
        """
        # Ensure tensor is complex-valued for IQ calculations
        if not torch.is_complex(iq_tensor):
            # If passed as (B, C, T, 2) where dim-3 is Real/Imag
            if iq_tensor.shape[-1] == 2:
                iq_tensor = torch.view_as_complex(iq_tensor)
            else:
                # Treat as pure real signal if no complex dimension exists
                iq_tensor = iq_tensor.to(torch.complex64)

        # 1. Coherent Sum (Sum across channel dimension then square the magnitude)
        coherent_sum = torch.abs(torch.sum(iq_tensor, dim=1)) ** 2
        
        # 2. Incoherent Sum (Square the magnitude of each channel then sum)
        incoherent_sum = torch.sum(torch.abs(iq_tensor) ** 2, dim=1)
        
        # 3. Calculate CF
        num_channels = iq_tensor.shape[1]
        cf_map = coherent_sum / (num_channels * incoherent_sum + self.eps)
        return cf_map

    def compute_slsc(self, iq_tensor):
        """
        Computes the Short-Lag Spatial Coherence (SLSC) metric.
        Input shape: (B, C, T)
        """
        if not torch.is_complex(iq_tensor):
            if iq_tensor.shape[-1] == 2:
                iq_tensor = torch.view_as_complex(iq_tensor)
            else:
                iq_tensor = iq_tensor.to(torch.complex64)

        B, C, T = iq_tensor.shape
        slsc_map = torch.zeros((B, T), device=iq_tensor.device, dtype=torch.float32)
        
        # Total valid lags to accumulate
        total_lags = 0
        
        # Calculate cross-correlation for each lag up to max_lag
        for m in range(1, self.max_lag + 1):
            if m >= C:
                break
                
            # Slice neighboring channel pairs
            s_i = iq_tensor[:, 0:C-m, :]      # (B, C-m, T)
            s_im = iq_tensor[:, m:C, :]       # (B, C-m, T)
            
            # Cross-correlation numerator: Real component of (s_i * conj(s_im))
            num = torch.real(s_i * torch.conj(s_im))
            
            # Normalization denominators
            denom_i = torch.abs(s_i) ** 2
            denom_im = torch.abs(s_im) ** 2
            
            # Compute localized spatial correlation
            r_m = num / (torch.sqrt(denom_i * denom_im) + self.eps)
            
            # Average across the channel pairs for this specific lag
            slsc_map += torch.mean(r_m, dim=1)
            total_lags += 1
            
        return slsc_map / total_lags

    def forward(self, pred_channels, true_channels):
        """
        Calculates L1 loss between predicted and ground-truth CF and SLSC maps.
        Inputs: (B, C, T) or (B, C, T, 2)
        """
        # Calculate maps for true targets
        true_cf = self.compute_cf(true_channels)
        true_slsc = self.compute_slsc(true_channels)
        
        # Calculate maps for network predictions
        pred_cf = self.compute_cf(pred_channels)
        pred_slsc = self.compute_slsc(pred_channels)
        
        # Compute structural phase loss
        cf_loss = F.l1_loss(pred_cf, true_cf)
        slsc_loss = F.l1_loss(pred_slsc, true_slsc)
        
        # Total Coherence Penalty
        return cf_loss + slsc_loss



criterion_l1 = nn.L1Loss()
criterion_coherence = CoherenceLoss(slsc_lag_value=4)

# Forward pass through your 64 to 128 channel model
# Output shape: (Batch, 128, Time, 2) -> Last dimension holds Real/Imag
predicted_128_channels = model(sparse_64_channels) 

# 1. Base Signal Reconstruction Loss
loss_iq = criterion_l1(predicted_128_channels, ground_truth_128_channels)

# 2. Coherence / Grating Lobe Failure Mode Loss
loss_coherence = criterion_coherence(predicted_128_channels, ground_truth_128_channels)

# 3. Total Loss
total_loss = alpha * loss_iq + gamma * loss_coherence
total_loss.backward()