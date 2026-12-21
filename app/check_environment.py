import sys
import torch
import torchvision
import  numpy
import PIL
import sklearn
import fastapi

print("Python:",sys.version)
print("PyTorch",torch.__version__)
print("Torchvision:", torchvision.__version__)
print("NumPy:", numpy.__version__)
print("Pillow:", PIL.__version__)
print("Scikit-learn:", sklearn.__version__)
print("FastAPI:", fastapi.__version__)

print("CUDA available:",torch.cuda.is_available())

x=torch.rand(3,3)

print("\nTenst tensor:")
print(x)

print("\nEnvironment setup successful!")