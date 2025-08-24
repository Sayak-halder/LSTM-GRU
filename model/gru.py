import torch
import torch.nn as nn

class GRUCell(nn.Module):
    def __init__(self,input_size,hidden_size):
        super(GRUCell,self).__init__()
        self.input_size=input_size
        self.hidden_size=hidden_size

        self.W_ir=nn.Parameter(torch.randn(input_size,hidden_size))
        self.W_hr=nn.Parameter(torch.randn(hidden_size,hidden_size))
        self.b_ir=nn.Parameter(torch.randn(hidden_size))
        self.b_hr=nn.Parameter(torch.randn(hidden_size))

        self.W_iz=nn.Parameter(torch.randn(input_size,hidden_size))
        self.W_hz=nn.Parameter(torch.randn(hidden_size,hidden_size))
        self.b_iz=nn.Parameter(torch.randn(hidden_size))
        self.b_hz=nn.Parameter(torch.randn(hidden_size))

        self.W_in=nn.Parameter(torch.randn(input_size,hidden_size))
        self.W_hn=nn.Parameter(torch.randn(hidden_size,hidden_size))
        self.b_in=nn.Parameter(torch.randn(hidden_size))
        self.b_hn=nn.Parameter(torch.randn(hidden_size))

        self.reset_Parameters()

    def reset_Parameters(self):
        stdv=1.0/(self.hidden_size**0.5)
        for weight in self.parameters():
            weight.data.uniform_(-stdv,stdv)

    def forward(self,x,h_prev):
        r_t=torch.sigmoid(x @ self.W_ir+self.b_ir+h_prev @ self.W_hr+self.b_hr)
        z_t=torch.sigmoid(x @ self.W_iz+self.b_iz+h_prev @ self.W_hz+self.b_hz)
        n_t=torch.tanh(x @ self.W_in+self.b_in+r_t*(h_prev @ self.W_hn+self.b_hn))
        
        h_t=(1-z_t)*n_t+z_t*h_prev

        return h_t
    
class GRU(nn.Module):
    def __init__(self,input_size,hidden_size,num_layers=1,batch_first=True):
        super(GRU,self).__init__()
        self.input_size=input_size
        self.hidden_size=hidden_size
        self.num_layers=num_layers
        self.batch_first=batch_first

        self.cells=nn.ModuleList()
        for i in range(num_layers):
            input_dim=input_size if i==0 else hidden_size
            self.cells.append(GRUCell(input_dim,hidden_size))
        
    def forward(self,x,h_0=None):
        if self.batch_first:
            x=x.transpose(0,1)
        seq_len,batch_size,_=x.size()

        if h_0 is None:
            h_0=torch.zeros(self.num_layers,batch_size,self.hidden_size,device=x.device)
        
        h_n=[]
        output=x

        for layer in range(self.num_layers):
            h_prev=h_0[layer]
            layer_output=[]

            for t in range(seq_len):
                h_prev=self.cells[layer](output[t],h_prev)
                layer_output.append(h_prev)

            layer_output=torch.stack(layer_output,dim=0)
            output=layer_output
            h_n.append(h_prev)

        h_n=torch.stack(h_n,dim=0)

        if self.batch_first:
            output=output.transpose(0,1)

        return output,h_n