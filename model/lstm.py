import torch 
import torch.nn as nn

class LSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Gates
        self.W_ii = nn.Parameter(torch.randn(input_size, hidden_size))
        self.W_hi = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_i  = nn.Parameter(torch.randn(hidden_size))

        self.W_if = nn.Parameter(torch.randn(input_size, hidden_size))
        self.W_hf = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_f  = nn.Parameter(torch.randn(hidden_size))

        self.W_ig = nn.Parameter(torch.randn(input_size, hidden_size))
        self.W_hg = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_g  = nn.Parameter(torch.randn(hidden_size))

        self.W_io = nn.Parameter(torch.randn(input_size, hidden_size))
        self.W_ho = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_o  = nn.Parameter(torch.randn(hidden_size))

        self.reset_parameters()
    
    def reset_parameters(self):
        stdv = 1.0 / (self.hidden_size ** 0.5)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def forward(self, x_t, hc_prev):
        h_prev, c_prev = hc_prev

        i_t = torch.sigmoid(x_t @ self.W_ii + h_prev @ self.W_hi + self.b_i)
        f_t = torch.sigmoid(x_t @ self.W_if + h_prev @ self.W_hf + self.b_f)
        g_t = torch.tanh(  x_t @ self.W_ig + h_prev @ self.W_hg + self.b_g)
        o_t = torch.sigmoid(x_t @ self.W_io + h_prev @ self.W_ho + self.b_o)

        c_t = f_t * c_prev + i_t * g_t
        h_t = o_t * torch.tanh(c_t)

        return h_t, c_t
    

class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1, batch_first=True):
        super(LSTM, self).__init__()
        self.input_size  = input_size
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.batch_first = batch_first

        self.cells = nn.ModuleList([
            LSTMCell(input_size if i==0 else hidden_size, hidden_size)
            for i in range(num_layers)
        ])
    
    def forward(self, x, hc_0=None):
        if self.batch_first:
            x = x.transpose(0, 1)

        seq_len, batch_size, _ = x.size()

        if hc_0 is None:
            h_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
            c_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
        else:
            h_0, c_0 = hc_0

        h_n, c_n = [], []
        output = x

        for layer in range(self.num_layers):
            h_prev = h_0[layer]
            c_prev = c_0[layer]
            layer_output = []

            for t in range(seq_len):
                h_prev, c_prev = self.cells[layer](output[t], (h_prev, c_prev))
                layer_output.append(h_prev)

            output = torch.stack(layer_output, dim=0)
            h_n.append(h_prev)
            c_n.append(c_prev)

        h_n = torch.stack(h_n, dim=0)
        c_n = torch.stack(c_n, dim=0)

        if self.batch_first:
            output = output.transpose(0, 1)

        return output, (h_n, c_n)
