import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class TimeSeriesDataset(Dataset):
    def __init__(self,seq_length=10,num_samples=10000,input_size=5,output_size=1):
        self.seq_length=seq_length
        self.num_samples=num_samples
        self.input_size=input_size
        self.output_size=output_size

        self.X=np.random.rand(num_samples,seq_length,input_size)
        summed=self.X.sum(axis=2)
        self.y=np.sin(summed)[...,np.newaxis]+0.1*np.random.randn(num_samples,seq_length,output_size)

    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, index):
        return torch.FloatTensor(self.X[index]),torch.FloatTensor(self.y[index])
    