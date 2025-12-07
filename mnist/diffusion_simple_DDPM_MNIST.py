# Importa as principais bibliotecas
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import math
import os
import matplotlib.pyplot as plt
import time
from torchvision.datasets import CIFAR10

# 1. U-NET para estimar o ruído (εθ) — modelo DDPM/VP

class TimestepEmbedder(nn.Module):
    # Cria embeddings (vetores) que representam o tempo de difusão t
    def __init__(self, features):
        super().__init__()
        self.features = features
        # MLP para transformar o embedding senoidal em algo mais rico
        self.mlp = nn.Sequential(
            nn.Linear(features, features * 4),
            nn.GELU(),
            nn.Linear(features * 4, features)
        )

    def forward(self, t):
        # Calcula o embedding senoidal (igual ao usado em Transformers)
        half_dim = self.features // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]  # multiplica cada tempo por todas as frequências
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)  # concatena seno e cosseno
        return self.mlp(emb)  # aplica o MLP para obter o embedding final


class ConvBlock(nn.Module):
    # Bloco de convolução básico com normalização e ativação GELU
    def __init__(self, in_c, out_c, kernel_size=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size, padding=1),
            nn.GroupNorm(4, out_c),  # normalização em grupos (melhor p/ lotes pequenos)
            nn.GELU(),
            nn.Conv2d(out_c, out_c, kernel_size, padding=1),
            nn.GroupNorm(4, out_c),
            nn.GELU()
        )

    def forward(self, x):
        # Aplica as duas convoluções com normalização e ativação
        return self.conv(x)


class UNetDenoiser(nn.Module):
    # Modelo principal U-Net para estimar o ruído εθ(x_t, t)
    def __init__(self, in_channels=1, out_channels=1, base_channels=16, num_resolutions=2, time_emb_dim=32):
        super().__init__()
        self.time_embed = TimestepEmbedder(time_emb_dim)  # cria o módulo de embedding temporal
        self.inc = ConvBlock(in_channels, base_channels)  # primeira convolução
        self.downs, self.pools = nn.ModuleList(), nn.ModuleList()  # listas para blocos de descida

        curr_c = base_channels
        for _ in range(num_resolutions):
            # Cada etapa reduz a resolução e aumenta os canais
            self.downs.append(ConvBlock(curr_c, curr_c * 2))
            self.pools.append(nn.MaxPool2d(2))
            curr_c *= 2

        # Bloco intermediário (camada mais profunda)
        self.mid_block = ConvBlock(curr_c, curr_c)
        # Projeção do embedding de tempo para a dimensão atual
        self.time_proj = nn.Linear(time_emb_dim, curr_c)
        self.ups, self.up_pools = nn.ModuleList(), nn.ModuleList()

        for _ in range(num_resolutions):
            # Camadas de subida com convolução transposta
            self.up_pools.append(nn.ConvTranspose2d(curr_c, curr_c // 2, 2, 2))
            self.ups.append(ConvBlock(curr_c, curr_c // 2))
            curr_c //= 2

        # Camada final para reduzir canais até o número de saída
        self.outc = nn.Conv2d(base_channels, out_channels, 1)

    def forward(self, x, t_normalized):
        # Gera o embedding temporal a partir de t normalizado [0,1]
        t_emb = self.time_embed(t_normalized)

        # Camada inicial
        x = self.inc(x)
        skips = [x]  # guarda a primeira saída para o skip connection

        # Passa pelas camadas de descida
        for down, pool in zip(self.downs, self.pools):
            x = pool(x)     # reduz a resolução pela metade
            x = down(x)     # aplica convoluções
            skips.append(x) # salva para o skip connection

        # Parte central da U-Net
        x = self.mid_block(x)
        # Adiciona o embedding temporal no centro da rede
        t_bias = self.time_proj(t_emb)[:, :, None, None]  # reshape p/ broadcast
        x = x + t_bias
        x = self.mid_block(x)

        # Fase de subida (decodificação)
        skips = skips[:-1]
        for up_pool, up in zip(self.up_pools, self.ups):
            x = up_pool(x)           # aumenta a resolução
            skip_x = skips.pop()     # pega o último skip connection
            x = torch.cat([x, skip_x], dim=1)  # concatena canais
            x = up(x)                # refina a saída

        # Camada final gera a predição do ruído εθ
        return self.outc(x)

# 2. Difusão Variance-Preserving (VP) — DDPM-style

def linear_beta_schedule(timesteps, beta_start=1e-4, beta_end=0.02):
    # Cria uma sequência linear de valores beta (intensidade do ruído)
    return torch.linspace(beta_start, beta_end, timesteps)


def forward_diffusion_sample(x_0, t, betas):
    # Calcula o produto cumulativo dos (1 - betas)
    sqrt_alphas_cumprod = torch.sqrt(torch.cumprod(1 - betas, dim=0)).to(x_0.device)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - torch.cumprod(1 - betas, dim=0)).to(x_0.device)

    # Gera ruído aleatório com mesma forma da imagem original
    noise = torch.randn_like(x_0)

    # Seleciona os coeficientes correspondentes ao passo t
    sqrt_alpha_t = sqrt_alphas_cumprod[t][:, None, None, None]
    sqrt_one_minus_t = sqrt_one_minus_alphas_cumprod[t][:, None, None, None]

    # Aplica a fórmula da difusão: x_t = sqrt(alpha)*x_0 + sqrt(1-alpha)*ruído
    x_t = sqrt_alpha_t * x_0 + sqrt_one_minus_t * noise
    return x_t, noise  # retorna o x_t ruidoso e o ruído real usado


def loss_fn(model, x_0, betas, N):
    # Sorteia aleatoriamente um tempo t para cada imagem no batch
    t = torch.randint(0, N, (x_0.size(0),), device=x_0.device)

    # Gera x_t e o ruído real
    x_t, noise = forward_diffusion_sample(x_0, t, betas)

    # Normaliza t para o intervalo [0, 1]
    t_norm = t.float() / (N - 1)

    # Faz a predição do ruído usando o modelo
    pred_noise = model(x_t, t_norm)

    # Calcula a média dos erros quadráticos (MSE)
    return torch.mean((noise - pred_noise) ** 2)

# 3. Reverse Sampling — Difusão inversa (geração)

@torch.no_grad()  # desativa gradientes (inference)
def sample(model, betas, N, shape, device):
    model.eval()  # modo de avaliação (sem dropout etc.)

    # Começa de puro ruído gaussiano
    x = torch.randn(shape, device=device)

    # Calcula α_t = 1 - β_t e o produto cumulativo ᾱ_t
    alphas = 1 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)

    # Loop reverso: de t=N-1 até t=0
    for t in reversed(range(N)):
        # Cria tensor com o valor de tempo normalizado
        t_tensor = torch.full((shape[0],), t / (N - 1), device=device)

        # Prediz o ruído no passo t
        pred_noise = model(x, t_tensor)

        # Calcula coeficientes da fórmula reversa
        alpha_t = alphas[t]
        alpha_bar_t = alphas_cumprod[t]
        coef1 = 1 / torch.sqrt(alpha_t)
        coef2 = (1 - alpha_t) / torch.sqrt(1 - alpha_bar_t)

        # Atualiza x_t → x_{t-1}
        x = coef1 * (x - coef2 * pred_noise)

        # Adiciona ruído aleatório se ainda não chegou em t=0
        if t > 0:
            noise = torch.randn_like(x)
            sigma_t = torch.sqrt(betas[t])
            x = x + sigma_t * noise

    # Normaliza para o intervalo [0, 1] para exibir como imagem
    return (x.clamp(-1, 1) + 1) / 2

# 4. Plot das imagens geradas

def plot_samples(samples, title="Amostras Geradas (VP-DDPM)"):
    n = int(np.sqrt(samples.size(0)))  # calcula número de linhas/colunas do grid
    fig, axes = plt.subplots(n, n, figsize=(n * 1.5, n * 1.5))
    fig.suptitle(title, fontsize=16)

    # Exibe cada imagem no grid
    for i, ax in enumerate(axes.flat):
        if i < samples.size(0):
            ax.imshow(samples[i].squeeze().cpu().numpy(), cmap='gray')
        ax.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("generated_samples_vp.png")  # salva o resultado
    plt.show()

# 5. Treinamento do modelo
def train(resume=True):
    batch_size = 128
    lr = 2e-4
    epochs = 50
    N = 1000  # número de passos de difusão
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Gera a sequência de betas (intensidade de ruído)
    betas = linear_beta_schedule(N).to(device)

    # Transformações nas imagens: tensor + normalização [-1,1]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x * 2 - 1)
    ])

    # Carrega o dataset MNIST
    dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Instancia o modelo e o otimizador
    model = UNetDenoiser().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    start_epoch = 0

    # Se já existe um modelo salvo, carregar para continuar
    if resume and os.path.exists("ddpm_mnist.pth"):
        checkpoint = torch.load("ddpm_mnist.pth", map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint.get('epoch', 0)
        betas = checkpoint.get('betas', betas).to(device)
        print(f"Modelo carregado! Continuando a partir da epoch {start_epoch}...")

    print(f"Treinando modelo VP-DDPM em {device}...")
    start_time = time.time()
    # Loop principal de treinamento
    for epoch in range(start_epoch, start_epoch + epochs):
        epoch_start = time.time()
        total_loss = 0
        for imgs, _ in loader:
            imgs = imgs.to(device)  # envia batch para GPU/CPU
            optimizer.zero_grad()
            loss = loss_fn(model, imgs, betas, N)  # calcula a loss
            loss.backward()  # backpropagation
            optimizer.step()  # atualiza pesos
            total_loss += loss.item()

        # Calcula loss média por epoch
        avg_loss = total_loss / len(loader)
        epoch_end = time.time()
        elapsed = epoch_end - epoch_start   
        print(f"Epoch [{epoch+1}/{epochs + start_epoch}] - Loss média: {avg_loss:.5f} - Tempo: {elapsed:.2f}s")


        # Gera amostras visuais a cada 50 epochs
        if (epoch + 1) % 500 == 0:
            samples = sample(model, betas, N, (16, 1, 28, 28), device)
            plot_samples(samples, title=f"Amostras (Epoch {epoch+1})")

    total_time = time.time() - start_time  
    print(f"\nTreinamento finalizado em {total_time/60:.2f} minutos.")

    # Salva o modelo treinado
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch + 1,  # salva até qual epoch treinou
        'betas': betas.cpu()
    }, "ddpm_mnist.pth")

    print("Modelo salvo em ddpm_mnist.pth")

    # Gera amostras finais ao terminar o treino
    print("\nGerando amostras finais...")
    samples = sample(model, betas, N, (16, 1, 28, 28), device)
    plot_samples(samples, "Amostras Finais VP-DDPM")

# Executa o treinamento se o arquivo for rodado diretamente
if __name__ == '__main__':
    train()