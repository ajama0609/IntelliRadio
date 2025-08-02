import torch 
import torch.nn as nn 
import numpy as np 
from torch.utils.data import DataLoader, TensorDataset 
import torch.optim as optim
from ipdb import set_trace

data = np.fromfile('ouput', dtype=np.complex64)  
labels = np.fromfile('input', dtype=np.complex64) 

seq_len = 128
min_len = min(len(data), len(labels))
min_len -= min_len % seq_len  # make divisible by seq_len 

data_trimmed = data[:min_len]
labels_trimmed = labels[:min_len] 

total_samples = data_trimmed.shape[0]  # 843,136
num_sequences = total_samples // seq_len # integer division

trimmed_length = num_sequences * seq_len  # truncate excess samples if any

I_train = np.real(data_trimmed)
Q_train = np.imag(data_trimmed)
I_true = np.real(labels_trimmed)
Q_true = np.imag(labels_trimmed) 

data = np.column_stack((I_train, Q_train)) 
labels = np.column_stack((I_true, Q_true)) 

#set_trace()

X = data_trimmed.reshape((num_sequences, seq_len, 1))
y = labels_trimmed.reshape((num_sequences, seq_len, 1)) 

X_tensor = torch.tensor(X, dtype=torch.float32)  
y_tensor = torch.tensor(y, dtype=torch.float32)  

 
class LSTMModel(nn.Module):
    def __init__(self, features, hidden_size=32, output_size=2, bidirectional=True):
        super(LSTMModel, self).__init__()

        self.bidirectional = bidirectional
        self.hidden_size = hidden_size
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=features,
            hidden_size=hidden_size,
            num_layers=3,
            batch_first=True,
            bidirectional=bidirectional
        )

        self.norm = nn.BatchNorm1d(hidden_size * self.num_directions)
        self.fc = nn.Linear(hidden_size * self.num_directions, output_size)
        self.loss_fn = nn.MSELoss()

    def forward(self, x, target=None):
        # x shape: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)  # lstm_out shape: (batch, seq_len, hidden*directions)

        # Apply batch norm to each timestep
        batch_size, seq_len, hidden = lstm_out.shape
        norm_input = lstm_out.reshape(-1, hidden)  # flatten time dimension
        norm_output = self.norm(norm_input)        # batch norm
        norm_output = norm_output.reshape(batch_size, seq_len, hidden)

        logits = self.fc(norm_output)  # shape: (batch, seq_len, output_size)

        if target is not None:
            loss = self.loss_fn(logits, target)
            return logits, loss
        return logits 
# Hyperparameters
batch_size = 64
epochs = 30
learning_rate = 1e-3

# Datasets and DataLoader
dataset = TensorDataset(X_tensor, y_tensor)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Model, optimizer
model = LSTMModel(features=X_tensor.shape[2], output_size=2)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Training Loop
model.train()
for epoch in range(epochs):
    total_loss = 0
    for batch_x, batch_y in dataloader:
        optimizer.zero_grad()
        preds, loss = model(batch_x, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.6f}")