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
    def __init__(self, features):
        super().__init__()
        self.features = features
        self.mlp = nn.Sequential(
            nn.Linear(features, features * 4),
            nn.GELU(),
            nn.Linear(features * 4, features)
        )

    def forward(self, t):
        half_dim = self.features // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        return self.mlp(emb)


class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size, padding=1),
            nn.GroupNorm(4, out_c),
            nn.GELU(),
            nn.Conv2d(out_c, out_c, kernel_size, padding=1),
            nn.GroupNorm(4, out_c),
            nn.GELU()
        )

    def forward(self, x):
        return self.conv(x)


class UNetDenoiser(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, base_channels=32, num_resolutions=2, time_emb_dim=64):
        super().__init__()
        self.time_embed = TimestepEmbedder(time_emb_dim)
        self.inc = ConvBlock(in_channels, base_channels)
        self.downs, self.pools = nn.ModuleList(), nn.ModuleList()

        curr_c = base_channels
        for _ in range(num_resolutions):
            self.downs.append(ConvBlock(curr_c, curr_c * 2))
            self.pools.append(nn.MaxPool2d(2))
            curr_c *= 2

        self.mid_block = ConvBlock(curr_c, curr_c)
        self.time_proj = nn.Linear(time_emb_dim, curr_c)
        self.ups, self.up_pools = nn.ModuleList(), nn.ModuleList()

        for _ in range(num_resolutions):
            self.up_pools.append(nn.ConvTranspose2d(curr_c, curr_c // 2, 2, 2))
            self.ups.append(ConvBlock(curr_c, curr_c // 2))
            curr_c //= 2

        self.outc = nn.Conv2d(base_channels, out_channels, 1)

    def forward(self, x, t_normalized):
        t_emb = self.time_embed(t_normalized)
        x = self.inc(x)
        skips = [x]

        for down, pool in zip(self.downs, self.pools):
            x = pool(x)
            x = down(x)
            skips.append(x)

        x = self.mid_block(x)
        t_bias = self.time_proj(t_emb)[:, :, None, None]
        x = x + t_bias
        x = self.mid_block(x)

        skips = skips[:-1]
        for up_pool, up in zip(self.up_pools, self.ups):
            x = up_pool(x)
            skip_x = skips.pop()
            x = torch.cat([x, skip_x], dim=1)
            x = up(x)

        return self.outc(x)

# 2. Difusão Variance-Preserving (VP)

def linear_beta_schedule(timesteps, beta_start=1e-4, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, timesteps)


def forward_diffusion_sample(x_0, t, betas):
    sqrt_alphas_cumprod = torch.sqrt(torch.cumprod(1 - betas, dim=0)).to(x_0.device)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - torch.cumprod(1 - betas, dim=0)).to(x_0.device)

    noise = torch.randn_like(x_0)
    sqrt_alpha_t = sqrt_alphas_cumprod[t][:, None, None, None]
    sqrt_one_minus_t = sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
    x_t = sqrt_alpha_t * x_0 + sqrt_one_minus_t * noise
    return x_t, noise


def loss_fn(model, x_0, betas, N):
    t = torch.randint(0, N, (x_0.size(0),), device=x_0.device)
    x_t, noise = forward_diffusion_sample(x_0, t, betas)
    t_norm = t.float() / (N - 1)
    pred_noise = model(x_t, t_norm)
    return torch.mean((noise - pred_noise) ** 2)


@torch.no_grad()
def sample(model, betas, N, shape, device):
    model.eval()
    x = torch.randn(shape, device=device)
    alphas = 1 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)

    for t in reversed(range(N)):
        t_tensor = torch.full((shape[0],), t / (N - 1), device=device)
        pred_noise = model(x, t_tensor)
        alpha_t = alphas[t]
        alpha_bar_t = alphas_cumprod[t]
        coef1 = 1 / torch.sqrt(alpha_t)
        coef2 = (1 - alpha_t) / torch.sqrt(1 - alpha_bar_t)
        x = coef1 * (x - coef2 * pred_noise)
        if t > 0:
            noise = torch.randn_like(x)
            sigma_t = torch.sqrt(betas[t])
            x = x + sigma_t * noise

    return (x.clamp(-1, 1) + 1) / 2


def plot_samples(samples, title="Amostras Geradas (VP-DDPM)"):
    n = int(np.sqrt(samples.size(0)))
    fig, axes = plt.subplots(n, n, figsize=(n * 1.5, n * 1.5))
    fig.suptitle(title, fontsize=16)

    for i, ax in enumerate(axes.flat):
        if i < samples.size(0):
            img = samples[i].permute(1, 2, 0).cpu().numpy()
            img = (img - img.min()) / (img.max() - img.min())
            ax.imshow(img)
        ax.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("generated_samples_cifar10.png")
    plt.show()


def train(resume=True):
    batch_size = 128
    lr = 2e-4
    epochs = 50
    N = 1000
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    betas = linear_beta_schedule(N).to(device)

    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    dataset = CIFAR10('./data', train=True, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = UNetDenoiser(in_channels=3, out_channels=3, base_channels=32).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    start_epoch = 0
    model_path = "ddpm_cifar10.pth"

    if resume and os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint.get('epoch', 0)
        betas = checkpoint.get('betas', betas).to(device)
        print(f"Modelo carregado! Continuando a partir da epoch {start_epoch}...")

    print(f"Treinando modelo VP-DDPM (CIFAR-10) em {device}...")
    start_time = time.time()

    for epoch in range(start_epoch, start_epoch + epochs):
        epoch_start = time.time()
        total_loss = 0
        for imgs, _ in loader:
            imgs = imgs.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model, imgs, betas, N)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        elapsed = time.time() - epoch_start
        print(f"Epoch [{epoch+1}/{epochs + start_epoch}] - Loss média: {avg_loss:.5f} - Tempo: {elapsed:.2f}s")

    total_time = time.time() - start_time
    print(f"\nTreinamento finalizado em {total_time/60:.2f} minutos.")

    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch + 1,
        'betas': betas.cpu()
    }, model_path)

    print(f"Modelo salvo em {model_path}")

    print("\nGerando amostras finais...")
    samples = sample(model, betas, N, (16, 3, 32, 32), device)
    plot_samples(samples, "Amostras Finais CIFAR-10")


if __name__ == '__main__':
    train()
