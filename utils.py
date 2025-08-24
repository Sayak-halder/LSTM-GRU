import torch 
import time
import numpy as np
import matplotlib.pyplot as plt

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_model(model,train_loader,criterion,optimizer,device,num_epochs=10):
    model.train()
    train_losses=[]
    start_time=time.time()

    for epoch in range(num_epochs):
        epoch_loss=0.0
        for batch_x,batch_y in train_loader:
            batch_x,batch_y=batch_x.to(device),batch_y.to(device)

            optimizer.zero_grad()
            outputs,_=model(batch_x)
            loss=criterion(outputs,batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss+=loss.item()
        
        avg_loss=epoch_loss/len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}, Time: {time.time()-start_time:.2f}s")
    
    training_time=time.time()-start_time
    return train_losses,training_time

def evaluate_model(model,test_loader,criterion,device):
    model.eval()
    total_loss=0.0
    start_time=time.time()

    with torch.no_grad():
        for batch_x,batch_y in test_loader:
            batch_x,batch_y=batch_x.to(device),batch_y.to(device)
            outputs,_=model(batch_x)
            loss=criterion(outputs,batch_y)
            total_loss+=loss.item()
    
    avg_loss=total_loss/len(test_loader)
    evaluation_time=(time.time()-start_time)/len(test_loader)
    return avg_loss,evaluation_time

def plot_loss(gru_results,lstm_results):
    fig,axes=plt.subplots(1,2,figsize=(12,4))

    axes[0].plot(gru_results[0],label='GRU')
    axes[0].plot(lstm_results[0],label='LSTM')
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    metrics=['Training Time (s)','Inference Time (s)','Test Loss']
    gru_metrics=[gru_results['training_time'],gru_results['inference_time'],gru_results['test_loss']]
    lstm_metrics=[lstm_results['training_time'],lstm_results['inference_time'],lstm_results['test_loss']]

    x=np.arrange(len(metrics))
    width=0.35

    axes[1].bar(x-width/2,gru_metrics,width,label='GRU')
    axes[1].bar(x+width/2,lstm_metrics,width,label='LSTM')
    axes[1].set_xlabel("Metrics")
    axes[1].set_ylabel("Value")
    axes[1].set_title("Metrics Comparison")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metrics)
    axes[1].legend()
    axes[1].grid(True,axis='y')

    plt.tight_layout()
    plt.savefig('results.png')
    plt.show()