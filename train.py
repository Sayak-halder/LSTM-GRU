import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from model.gru import GRU
from model.lstm import LSTM
from data.sample_data import TimeSeriesDataset
from utils import *
import json

def main():
    input_size=5
    hidden_size=32
    output_size=1
    num_layers=2
    batch_size=32
    num_epochs=20
    learning_rate=0.001

    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset=TimeSeriesDataset(
        seq_length=10,
        num_samples=10000,
        input_size=input_size,
        output_size=output_size
    )

    train_size=int(0.8*len(dataset))
    test_size=len(dataset)-train_size
    train_dataset,test_dataset=random_split(dataset,[train_size,test_size])

    train_loader=DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_loader=DataLoader(test_dataset,batch_size=batch_size,shuffle=False)
    
    gru_model=GRU(input_size,hidden_size,num_layers).to(device)
    lstm_model=LSTM(input_size,hidden_size,num_layers).to(device)

    criterion=nn.MSELoss()
    gru_optimizer=torch.optim.Adam(gru_model.parameters(),lr=learning_rate)
    lstm_optimizer=torch.optim.Adam(lstm_model.parameters(),lr=learning_rate)

    print(f"GRU Parameters: {count_parameters(gru_model)}")
    print(f"LSTM Parameters: {count_parameters(lstm_model)}")

    print("Training GRU model...")
    gru_train_loss,gru_training_time=train_model(
        gru_model,
        train_loader,
        criterion,
        gru_optimizer,
        device,
        num_epochs=num_epochs
    )
    gru_test_loss,gru_inference_time=evaluate_model(
        gru_model,
        test_loader,
        criterion,
        device
    )

    print("Training LSTM model...")
    lstm_train_loss,lstm_training_time=train_model(
        lstm_model,
        train_loader,
        criterion,
        lstm_optimizer,
        device,
        num_epochs=num_epochs
    )
    lstm_test_loss,lstm_inference_time=evaluate_model(
        lstm_model,
        test_loader,
        criterion,
        device
    )

    results={
        'GRU':{
            'train_loss':gru_train_loss,
            'test_loss':gru_test_loss,
            'training_time':gru_training_time,
            'inference_time':gru_inference_time
        },
        'LSTM':{
            'train_loss':lstm_train_loss,
            'test_loss':lstm_test_loss,
            'training_time':lstm_training_time,
            'inference_time':lstm_inference_time
        }
    }

    with open('results.json','w') as f:
        json.dump(results,f,indent=4)

    print("_________Results___________")
    print(f"GRU: Training Time:{gru_training_time:.2f}s, Inference Time:{gru_inference_time:.2f}s, Test Loss:{gru_test_loss:.4f}")
    print(f"LSTM: Training Time:{lstm_training_time:.2f}s, Inference Time:{lstm_inference_time:.2f}s, Test Loss:{lstm_test_loss:.4f}")

    return results

if __name__=='__main__':
    main()

    