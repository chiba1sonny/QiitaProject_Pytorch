"""Compare explicit forward propagation with nn.Sequential."""
import torch
from torch import nn


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(1000, 100)
        self.dropout = nn.Dropout(0.3)
        self.output = nn.Linear(100, 10)

    def forward(self, x):
        return self.output(self.dropout(torch.relu(self.hidden(x))))


if __name__ == "__main__":
    torch.manual_seed(0)
    net = Classifier()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    logits = net(torch.randn(4, 1000))
    loss = nn.CrossEntropyLoss()(logits, torch.arange(4))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print("Logits:", tuple(logits.shape), "Loss:", loss.item())
