import matplotlib.pyplot as plt
import torch
from torchvision import datasets, transforms

# Mesmas transformações usadas no treino
transform = transforms.Compose([
    transforms.ToTensor()
])

# Carrega o conjunto de teste do MNIST
test_dataset = datasets.MNIST(root='data', train=False, download=True, transform=transform)

# Pega as 5 primeiras imagens
fig, axes = plt.subplots(1, 5, figsize=(10, 2))
for i in range(5):
    image, label = test_dataset[i]
    axes[i].imshow(image.squeeze(), cmap='gray')
    axes[i].set_title(f"Label: {label}")
    axes[i].axis('off')

plt.show()

print(f"Formato de uma imagem: {image.shape}")  # (1, 28, 28)
