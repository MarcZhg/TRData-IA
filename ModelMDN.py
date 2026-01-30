import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.stats import norm

def gmm_cdf(x, weights, means, stds):
    """
    Calcule la CDF (on utilise pour KS et pour tracer graphes)
    """
    cdf_val = np.zeros_like(x, dtype=float)
    for w, m, s in zip(weights, means, stds):
        cdf_val += w * norm.cdf(x, loc=m, scale=s)
    return cdf_val

class MDN(nn.Module):
    def __init__(self, input_dim, hidden_size, k, max_sigma=1.0):
        super().__init__()
        self.k = k
        self.max_sigma = max_sigma

        self.base = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
        )
        
        self.mean = nn.Linear(hidden_size, k)    
        self.std = nn.Linear(hidden_size, k)     
        self.weights = nn.Linear(hidden_size, k)
        
    def forward(self, x):
        x = self.base(x) 
        mean = self.mean(x)
        std = self.max_sigma * torch.sigmoid(self.std(x)) + 1e-4
        weights = F.softmax(self.weights(x), dim=1)
        return mean, std, weights

    def smart_init(self):
        initial_centers = np.linspace(-3, 3, self.k)
        self.mean.bias.data = torch.from_numpy(initial_centers).float()
        self.weights.bias.data.fill_(0.0) 
        self.std.bias.data.fill_(-2.0) 