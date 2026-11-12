# temporal_liquid.py 
import torch
import torch.nn as nn

# ----------------------------------------------------------------------
# Random wiring + simplified Liquid Time-Constant (LTC/LIF-based) layer
# ----------------------------------------------------------------------

class _RandomWiring:
    """
    Random (here dense) wiring definition for Liquid/LIF network.
    - Defines neuron-to-neuron adjacency and input-to-neuron sensory links.
    - Initializes reversal potentials (erev).
    """
    def __init__(self, input_dim, output_dim, neuron_count):
        self.input_dim  = input_dim
        self.output_dim = output_dim
        self.neuron_count = neuron_count
        # Fully dense adjacency (all ones) for simplicity
        self.adjacency_matrix         = torch.ones(neuron_count, neuron_count)
        self.sensory_adjacency_matrix = torch.ones(input_dim, neuron_count)

    def erev_initializer(self):
        # Initialize neuron-to-neuron reversal potentials
        return torch.empty(self.neuron_count, self.neuron_count).uniform_(-0.2,0.2)

    def sensory_erev_initializer(self):
        # Initialize sensory reversal potentials
        return torch.empty(self.input_dim, self.neuron_count).uniform_(-0.2,0.2)


class _LIFLayer(nn.Module):
    """
    Leaky Integrate-and-Fire (LIF) neuron layer with ODE unfolding.
    - Models continuous-time dynamics with discrete iterative updates.
    - Each neuron integrates input current and leaks toward vleak.
    """
    def __init__(self, wiring, ode_unfolds=11, eps=1e-8):
        super().__init__()
        self.wiring = wiring
        n, din = wiring.neuron_count, wiring.input_dim
        sp = nn.Softplus()

        # Neuron membrane + synaptic parameters
        self.gleak = nn.Parameter(torch.rand(n).mul(0.999).add(0.001))    # leak conductance
        self.vleak = nn.Parameter(torch.empty(n).uniform_(-0.2,0.2))      # leak potential
        self.cm    = nn.Parameter(torch.empty(n).uniform_(0.4,0.6))       # membrane capacitance

        # Synapse weights + nonlinearities
        self.w     = nn.Parameter(torch.rand(n,n).mul(0.999).add(0.001))  # recurrent weights
        self.mu    = nn.Parameter(torch.empty(n,n).uniform_(0.3,0.8))     # sigmoid center
        self.sigma = nn.Parameter(torch.empty(n,n).uniform_(3,8))         # sigmoid slope
        self.erev  = nn.Parameter(wiring.erev_initializer())              # reversal potential

        # Sensory synapses (input to neurons)
        self.sens_w     = nn.Parameter(torch.rand(din,n).mul(0.999).add(0.001))
        self.sens_mu    = nn.Parameter(torch.empty(din,n).uniform_(0.3,0.8))
        self.sens_sigma = nn.Parameter(torch.empty(din,n).uniform_(3,8))
        self.sens_erev  = nn.Parameter(wiring.sensory_erev_initializer())

        # Connectivity masks
        self.mask  = wiring.adjacency_matrix
        self.smask = wiring.sensory_adjacency_matrix

        self.ode_unfolds, self.eps = ode_unfolds, eps
        self.sp = sp

    def _sigmoid(self, v, mu, sigma):
        """
        Nonlinear activation gating function.
        Takes neuron membrane voltage v, and applies a sigmoid centered at mu.
        """
        v = v.unsqueeze(2)  # [B,N,1]
        return torch.sigmoid(sigma.unsqueeze(0) * (v - mu.unsqueeze(0)))

    def forward(self, inputs, state, elapsed_time=0.033):
        """
        Forward LIF dynamics update.
        inputs: [B, input_dim]
        state:  [B, neuron_count] (membrane potential)
        Returns: updated membrane potential v
        """
        v = state
        sp = self.sp

        # Sensory (input-to-neuron) activations
        s_act = sp(self.sens_w).unsqueeze(0) * self._sigmoid(inputs, self.sens_mu, self.sens_sigma)
        s_act = s_act * self.smask.to(inputs.device)
        s_rev = s_act * self.sens_erev.to(inputs.device)

        # Sensory contributions to numerator/denominator
        num_s, den_s = torch.sum(s_rev,1), torch.sum(s_act,1)

        # Capacitance term normalized by integration step
        cm_t = sp(self.cm) / (elapsed_time / self.ode_unfolds)
        w_p  = sp(self.w)

        # ODE unfolding loop: iterative update to approximate continuous dynamics
        for _ in range(self.ode_unfolds):
            w_act = w_p * self._sigmoid(v, self.mu, self.sigma)
            w_act = w_act * self.mask.to(inputs.device)
            rev   = w_act * self.erev.to(inputs.device)

            # Compute numerator (input + recurrent + leak) and denominator (conductances)
            num   = torch.sum(rev,1) + num_s
            den   = torch.sum(w_act,1) + den_s
            gleak = sp(self.gleak)

            # Update membrane potential
            v = (cm_t * v + gleak * self.vleak + num) / (cm_t + gleak + den + self.eps)

        return v


class _LTCCell(nn.Module):
    """
    Liquid Time-Constant (LTC) cell wrapper:
    - Contains LIF neuron layer
    - Adds a readout (linear) projecting neuron state -> output_dim
    """
    def __init__(self, wiring):
        super().__init__()
        self.wiring = wiring
        self.neuron = _LIFLayer(wiring)
        self.readout = torch.nn.Linear(self.wiring.neuron_count, self.wiring.output_dim)

    def forward(self, x, h, elapsed_time=0.033):
        v = self.neuron(x, h, elapsed_time)
        out = self.readout(v)
        return out, v


class LiquidLayer(nn.Module):
    """
    High-level Liquid wrapper.
    - Builds an LTC cell with random wiring.
    - Consumes temporal sequence x_seq [B,T,C] (single-pixel time series).
    - Returns final output vector [B, C_out].
    """
    def __init__(self, input_dim, output_dim=None, hidden_dim=64):
        super().__init__()
        if output_dim is None:
            output_dim = input_dim
        self.wiring = _RandomWiring(input_dim, output_dim, hidden_dim)
        self.cell   = _LTCCell(self.wiring)

    def forward(self, x_seq):
        B, T, C = x_seq.shape
        # Initialize hidden membrane potentials
        h = x_seq.new_zeros(B, self.cell.wiring.neuron_count)
        out = None
        # Process sequence frame-by-frame
        for t in range(T):
            out, h = self.cell(x_seq[:, t, :], h)
        return out  # [B, C_out]


class TemporalAggregator(nn.Module):
    """
    Liquid-only temporal aggregator for feature maps.
    Input:  x_seq [B, T, C, H, W] (temporal sequence of feature maps)
    Output: if return_sequence=False -> [B,1,C,H,W] (last time step only)
            if return_sequence=True  -> [B,T',C,H,W] (subsampled sequence)
    """
    def __init__(self, in_channels=128, liquid_hidden=64):
        super().__init__()
        self.mode = "liquid"  
        self.liquid = LiquidLayer(input_dim=in_channels, output_dim=in_channels, hidden_dim=liquid_hidden)

    def forward(self, x_seq, return_sequence: bool=False, time_stride: int=1):
        B, T, C, H, W = x_seq.shape
        # Flatten spatial dims so each pixel evolves its own time-series
        x_flat = x_seq.permute(0,3,4,1,2).contiguous().view(B*H*W, T, C)  # [BHW,T,C]

        # Initialize hidden state for all pixel-neurons
        N = self.liquid.cell.wiring.neuron_count
        h = x_seq.new_zeros(B*H*W, N)

        outs = []
        for t in range(T):
            # Process frame t for all spatial locations
            out_t, h = self.liquid.cell(x_flat[:, t, :], h)  # [BHW,C]
            if return_sequence and (t % max(1, time_stride) == 0):
                # Reshape back to [B,C,H,W]
                o = out_t.view(B, H, W, C).permute(0,3,1,2).contiguous()
                outs.append(o)

        # Always keep last output
        out_last = out_t.view(B, H, W, C).permute(0,3,1,2).contiguous()  # [B,C,H,W]

        if not return_sequence:
            return out_last.unsqueeze(1)  # [B,1,C,H,W]

        if len(outs) == 0:
            outs = [out_last]
        y = torch.stack(outs, dim=1)  # [B,T',C,H,W]
        return y
