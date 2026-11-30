"""Three-channel WGAN-GP training skeleton for the synthetic F1* dataset.

The model consumes joint 24-hour profiles in channel-first form:
    [batch, 3, 24] = [load, wind, solar].

Stage 1 learns the normal joint distribution with adversarial loss only.
Stage 2 adapts on the deterministic Top-32 high-F1* train subset.  The full
LP/OPF solver is deliberately absent from this loop; it created the offline
labels and remains the final validation tool.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.autograd import grad
from torch.nn import functional as F

from synthetic_pipeline import build_dataloaders, physics_gd_batch


# Confirmed from research/datacase91_24.py: sum of wind_total/pv_total.
SYSTEM_WIND_CAPACITY = 31047.95
SYSTEM_PV_CAPACITY = 33796.747


class JointScaler:
    """Per-channel affine scaler between physical values and [-1, 1]."""

    def __init__(self, minimum: torch.Tensor, maximum: torch.Tensor):
        self.minimum = minimum.float().view(1, 3, 1)
        self.maximum = maximum.float().view(1, 3, 1)
        self.span = (self.maximum - self.minimum).clamp_min(1e-6)

    @classmethod
    def from_dataset(cls, dataset) -> "JointScaler":
        values = np.asarray(dataset.system_profiles, dtype=np.float32)
        minimum = torch.from_numpy(values.min(axis=(0, 1)))
        maximum = torch.from_numpy(values.max(axis=(0, 1)))
        return cls(minimum, maximum)

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        return 2.0 * (x - self.minimum.to(x.device)) / self.span.to(x.device) - 1.0

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return (x + 1.0) * self.span.to(x.device) / 2.0 + self.minimum.to(x.device)


class JointGenerator(nn.Module):
    """Conditional generator: noise + [risk flag, scaled F1*] -> [B, 3, 24]."""

    def __init__(self, noise_dim: int = 64, condition_dim: int = 2,
                 width: int = 96):
        super().__init__()
        self.noise_dim = noise_dim
        self.condition_dim = condition_dim
        self.base_width = width
        self.fc = nn.Linear(noise_dim + condition_dim, width * 6)
        self.block1 = nn.Sequential(
            nn.Upsample(size=12, mode="linear", align_corners=False),
            nn.Conv1d(width + condition_dim, width, kernel_size=5, padding=2),
            nn.BatchNorm1d(width), nn.LeakyReLU(0.2, inplace=True),
        )
        self.block2 = nn.Sequential(
            nn.Upsample(size=24, mode="linear", align_corners=False),
            nn.Conv1d(width + condition_dim, width // 2, kernel_size=5, padding=2),
            nn.BatchNorm1d(width // 2), nn.LeakyReLU(0.2, inplace=True),
        )
        self.out = nn.Conv1d(width // 2 + condition_dim, 3, kernel_size=5, padding=2)

    def _append_condition(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        c = condition.unsqueeze(-1).expand(-1, -1, x.shape[-1])
        return torch.cat((x, c), dim=1)

    def forward(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        x = self.fc(torch.cat((z, condition), dim=1)).view(len(z), self.base_width, 6)
        x = self.block1(self._append_condition(x, condition))
        x = self.block2(self._append_condition(x, condition))
        return torch.tanh(self.out(self._append_condition(x, condition)))


class PhysicsDCritic(nn.Module):
    """Wasserstein critic plus a continuous F1* regression head."""

    def __init__(self, condition_dim: int = 2, width: int = 64):
        super().__init__()
        self.condition_dim = condition_dim
        self.convs = nn.ModuleList([
            nn.Conv1d(3 + condition_dim, width, 5, stride=2, padding=2),
            nn.Conv1d(width + condition_dim, width * 2, 5, stride=2, padding=2),
            nn.Conv1d(width * 2 + condition_dim, width * 4, 5, stride=2, padding=2),
        ])
        self.hidden_dim = width * 4 + condition_dim
        self.fake_score = nn.Linear(self.hidden_dim, 1)
        self.f1_pred = nn.Linear(self.hidden_dim, 1)

    def forward(self, x: torch.Tensor, condition: torch.Tensor):
        h = x
        for conv in self.convs:
            c = condition.unsqueeze(-1).expand(-1, -1, h.shape[-1])
            h = F.leaky_relu(conv(torch.cat((h, c), dim=1)), negative_slope=0.2)
        pooled = torch.cat((h.mean(dim=-1), condition), dim=1)
        score = self.fake_score(pooled).squeeze(1)
        # F1* is nonnegative; training targets are scaled to [0, 1].
        f1_pred = F.softplus(self.f1_pred(pooled).squeeze(1))
        return score, f1_pred


def physics_g_loss(generated_output: torch.Tensor,
                   renewable_capacity: torch.Tensor,
                   net_load_upper: torch.Tensor | float | None = None,
                   balance_target: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Differentiable local constraints for physical generated profiles.

    ``generated_output`` is physical-unit ``[B, 3, 24]``.  The loss enforces
    nonnegative load/renewables and wind/PV available-capacity upper bounds.
    The net-load term is a copper-plate proxy: it penalizes negative net load
    and an excessive daily net-load range. It is not a replacement for nodal
    balance, PTDF limits, UC, or OPF.
    """
    load, wind, solar = generated_output[:, 0], generated_output[:, 1], generated_output[:, 2]
    cap = renewable_capacity.to(generated_output.device).view(1, 2, 1)
    renewable = torch.stack((wind, solar), dim=1)
    lower = F.relu(-generated_output).mean()
    upper = F.relu(renewable - cap).mean()
    net_load = load - wind - solar
    negative_net_load = F.relu(-net_load).pow(2).mean()
    net_load_range = net_load.amax(dim=-1) - net_load.amin(dim=-1)
    if net_load_upper is None:
        range_excess = torch.zeros((), device=generated_output.device)
    else:
        range_limit = torch.as_tensor(net_load_upper, dtype=generated_output.dtype,
                                      device=generated_output.device)
        range_excess = F.relu(net_load_range - range_limit).pow(2).mean()
    balance = torch.zeros((), device=generated_output.device)
    if balance_target is not None:
        balance = (net_load - balance_target.to(generated_output.device)).pow(2).mean()
    total = lower + upper + negative_net_load + range_excess + balance
    return {"total": total, "lower": lower, "renewable_upper": upper,
            "negative_net_load": negative_net_load,
            "net_load_range": range_excess, "balance": balance}


def gradient_penalty(critic: PhysicsDCritic, real: torch.Tensor,
                     fake: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
    alpha = torch.rand(len(real), 1, 1, device=real.device)
    mixed = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)
    score, _ = critic(mixed, condition)
    derivative = grad(score, mixed, torch.ones_like(score), create_graph=True)[0]
    return (derivative.flatten(1).norm(2, dim=1).sub(1.0).pow(2)).mean()


def _condition(batch: dict[str, torch.Tensor], f1_scale: float) -> torch.Tensor:
    target = (batch["f1_support"] / f1_scale).clamp(0.0, 1.0)
    return torch.stack((batch["risk_label"].float(), target), dim=1)


@dataclass
class TrainConfig:
    stage1_epochs: int = 10
    stage2_epochs: int = 50
    batch_size: int = 32
    lambda_physics: float = 1.0
    lambda_risk: float = 1.0
    gradient_penalty_weight: float = 10.0
    lr: float = 1e-4
    renewable_capacity: tuple[float, float] = (SYSTEM_WIND_CAPACITY, SYSTEM_PV_CAPACITY)
    seed: int = 2026


def _train_step(generator, critic, batch, scaler, f1_scale, gopt, dopt,
                stage: int, renewable_capacity, net_load_upper, config, device):
    data = physics_gd_batch(batch, device=device)
    real_physical = data["model_input"]
    real = scaler.transform(real_physical)
    condition = _condition(data, f1_scale)
    z = torch.randn(len(real), generator.noise_dim, device=device)

    with torch.no_grad():
        fake_for_d = generator(z, condition)
    real_score, real_f1 = critic(real, condition)
    fake_score, _ = critic(fake_for_d, condition)
    gp = gradient_penalty(critic, real, fake_for_d, condition)
    d_loss = fake_score.mean() - real_score.mean() + config.gradient_penalty_weight * gp
    f1_mse = torch.zeros((), device=device)
    if stage == 2:
        target_f1 = (data["f1_support"] / f1_scale).clamp(0.0, 1.0)
        f1_mse = F.mse_loss(real_f1, target_f1)
        d_loss = d_loss + f1_mse
    dopt.zero_grad(set_to_none=True)
    d_loss.backward()
    dopt.step()

    for parameter in critic.parameters():
        parameter.requires_grad_(False)
    z = torch.randn(len(real), generator.noise_dim, device=device)
    fake = generator(z, condition)
    fake_score, fake_f1 = critic(fake, condition)
    g_adv = -fake_score.mean()
    fake_physical = scaler.inverse(fake)
    g_physics = physics_g_loss(fake_physical, renewable_capacity,
                               net_load_upper=net_load_upper)
    # Negative sign asks the generator to increase the learned F1* direction.
    g_risk = -fake_f1.mean()
    if stage == 1:
        g_loss = g_adv
    else:
        g_loss = g_adv + config.lambda_physics * g_physics["total"] + config.lambda_risk * g_risk
    gopt.zero_grad(set_to_none=True)
    g_loss.backward()
    gopt.step()
    for parameter in critic.parameters():
        parameter.requires_grad_(True)
    return {"d_loss": float(d_loss.detach()), "g_loss": float(g_loss.detach()),
            "f1_mse": float(f1_mse.detach()), "physics_g": float(g_physics["total"].detach()),
            "risk_direction": float(g_risk.detach())}


def train_physics_gd(dataset_path: str | Path, config: TrainConfig | None = None,
                     device: str = "cpu") -> tuple[JointGenerator, PhysicsDCritic, list[dict]]:
    """Run Stage 1 then Stage 2 and return models plus scalar history."""
    config = config or TrainConfig()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    loaders = build_dataloaders(dataset_path, batch_size=config.batch_size, few_shot=32)
    train_dataset = loaders["train_dataset"]
    scaler = JointScaler.from_dataset(train_dataset)
    device_obj = torch.device(device)
    generator = JointGenerator().to(device_obj)
    critic = PhysicsDCritic().to(device_obj)
    gopt = torch.optim.Adam(generator.parameters(), lr=config.lr, betas=(0.0, 0.9))
    dopt = torch.optim.Adam(critic.parameters(), lr=config.lr, betas=(0.0, 0.9))
    f1_scale = max(float(np.nanmax(train_dataset.f1_support)), 1.0)
    renewable_capacity = torch.tensor(config.renewable_capacity, dtype=torch.float32,
                                      device=device_obj)
    net_load_upper = float(scaler.maximum[0, 0, 0].item())
    history = []
    for epoch in range(config.stage1_epochs):
        for batch in loaders["train"]:
            metrics = _train_step(generator, critic, batch, scaler, f1_scale, gopt, dopt,
                                  stage=1, renewable_capacity=renewable_capacity,
                                  net_load_upper=net_load_upper, config=config, device=device_obj)
            metrics.update({"stage": 1, "epoch": epoch})
            history.append(metrics)
    for epoch in range(config.stage2_epochs):
        for batch in loaders["few_shot"]:
            metrics = _train_step(generator, critic, batch, scaler, f1_scale, gopt, dopt,
                                  stage=2, renewable_capacity=renewable_capacity,
                                  net_load_upper=net_load_upper, config=config, device=device_obj)
            metrics.update({"stage": 2, "epoch": epoch})
            history.append(metrics)
    return generator, critic, history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("synthetic_power_dataset_v2_clean.npz"))
    parser.add_argument("--stage1-epochs", type=int, default=2000)
    parser.add_argument("--stage2-epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("formal_run"))
    parser.add_argument("--lambda-physics", type=float, default=0.10)
    parser.add_argument("--lambda-risk", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    config = TrainConfig(stage1_epochs=args.stage1_epochs, stage2_epochs=args.stage2_epochs,
                          batch_size=args.batch_size, lambda_physics=args.lambda_physics,
                          lambda_risk=args.lambda_risk, seed=args.seed)
    generator, critic, history = train_physics_gd(args.dataset, config, args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": generator.state_dict(), "noise_dim": generator.noise_dim,
                "condition_dim": generator.condition_dim, "config": vars(config)},
               args.output_dir / "generator.pt")
    torch.save({"model": critic.state_dict(), "condition_dim": critic.condition_dim,
                "config": vars(config)}, args.output_dir / "critic.pt")
    with (args.output_dir / "loss_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(history[0]))
        writer.writeheader(); writer.writerows(history)
    try:
        import matplotlib.pyplot as plt
        steps = np.arange(len(history))
        plt.figure(figsize=(10, 5))
        for key in ("d_loss", "g_loss", "f1_mse", "physics_g"):
            plt.plot(steps, [row[key] for row in history], label=key, alpha=0.85)
        plt.axvline(config.stage1_epochs * max(1, int(np.ceil(800 / config.batch_size))),
                    color="black", linestyle="--", label="Stage 2 start")
        plt.xlabel("update step"); plt.ylabel("loss / metric"); plt.legend(); plt.tight_layout()
        plt.savefig(args.output_dir / "loss_curves.png", dpi=160); plt.close()
    except ImportError:
        pass
    with torch.no_grad():
        z = torch.randn(4, generator.noise_dim, device=args.device)
        condition = torch.zeros(4, 2, device=args.device)
        print({"generator_shape": tuple(generator(z, condition).shape),
               "critic_heads": [tuple(v.shape) for v in critic(generator(z, condition), condition)],
               "steps": len(history), "device": args.device,
               "renewable_capacity": config.renewable_capacity,
               "output_dir": str(args.output_dir)})


if __name__ == "__main__":
    main()
