import torch
import torch.nn as nn

class SpectrogramCNN(nn.Module):
    def __init__(self, in_channels=4, seq_length=64, nperseg=16):
        super(SpectrogramCNN, self).__init__()
        
        # Determine frequency bins
        self.f_bins = nperseg // 2 + 1
        
        # Typical Conv architecture for small spectrogram windows
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        
        # Adaptive pooling to ensure fixed output before fully connected layer
        # regardless of exact time/freq dimensions
        self.adapt_pool = nn.AdaptiveAvgPool2d((2, 3)) 
        
        self.fc1 = nn.Linear(32 * 2 * 3, 64)
        self.relu3 = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # x is expected to be (Batch, Channels, Freqs, Times)
        x = x.float()
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        
        x = self.adapt_pool(x)
        x = torch.flatten(x, 1)
        
        x = self.fc1(x)
        x = self.relu3(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x
