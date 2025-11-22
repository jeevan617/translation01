import torch
model = torch.load("handwriting.pth", map_location="cpu")
model.eval()
print(model)