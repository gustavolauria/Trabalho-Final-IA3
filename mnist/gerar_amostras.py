import torch
import matplotlib.pyplot as plt
from diffusion_simple_DDPM_MNIST import UNetDenoiser, linear_beta_schedule, sample, plot_samples

# Configura o dispositivo (usa GPU se disponível)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Parâmetros do modelo e da difusão
N = 1000  # número de passos de difusão
betas = linear_beta_schedule(N).to(device)

# Instancia o modelo (mesma arquitetura usada no treino)
model = UNetDenoiser().to(device)

# Carrega pesos treinados
checkpoint = torch.load("ddpm_mnist.pth", map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
print(f"Modelo carregado com sucesso (época {checkpoint.get('epoch', '?')})")

# Gera novas amostras
print("Gerando novas amostras...")
samples = sample(model, betas, N, (16, 1, 28, 28), device)

# Exibe e salva o resultado
plot_samples(samples, title="Amostras Geradas (Modelo Treinado)")
print("Amostras salvas como 'generated_samples_vp.png'")
