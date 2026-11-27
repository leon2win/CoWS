"""Quick structural smoke test for the CoWS reproduction."""
import torch
from CoWS import CoWS

if __name__ == "__main__":
    torch.manual_seed(0)
    model = CoWS(dim=32, backbone="tiny")
    loss = model(torch.randn(2, 1, 512), torch.randn(2, 3, 76, 8))
    loss.backward()
    print(f"CoWS smoke test passed; contrastive loss={loss.item():.4f}")

# 访问 https://www.jetbrains.com/help/pycharm/ 获取 PyCharm 帮助
