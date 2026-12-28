"""Core of MiniLLM (reverse-KL on-policy distillation) for a tiny Gaussian toy.

Contract
--------
The task is conditional generation of a continuous response y given a prompt x.
The teacher is a fixed mixture of Gaussians p(y|x).  The student is a single
Gaussian q_theta(y|x), so it cannot express every mode of the teacher.  This is
the capacity mismatch used in the paper's toy experiment.

Shapes
------
x : torch.Tensor, shape (batch, 1)
y : torch.Tensor, shape (batch, n_samples)

Public functions
----------------
minillm_loss(student, teacher, x, n_samples=4, generator=None)
    Monte-Carlo estimate of reverse KL(q_theta || p), i.e. Eq. (1) of MiniLLM.
    Responses are sampled on-policy from the student.  For this continuous toy,
    reparameterization gives a low-variance gradient of the same reverse-KL
    objective.  Minimize this scalar loss.

forward_kl_loss(student, teacher, x, n_samples=4, generator=None)
    Standard KD / forward-KL baseline.  Responses are sampled from the teacher
    and the student is trained by maximum likelihood, which minimizes
    KL(p || q_theta) up to the teacher-entropy constant.  Minimize this loss.

evaluate_teacher_logprob(...) and evaluate_mode_accuracy(...)
    Task metrics computed from student-generated responses.
"""

import math

import torch
import torch.nn as nn


class GaussianStudent(nn.Module):
    """Unimodal student policy q_theta(y|x) = N(mean(x), std(x)^2)."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor):
        out = self.net(x)
        mean = out[:, 0]
        # Keep the scale finite and positive throughout training.
        std = torch.exp(out[:, 1].clamp(-2.0, 1.0))
        return mean, std

    def sample(self, x: torch.Tensor, n_samples: int = 1, generator=None):
        """Return y ~ q_theta(.|x), shape (batch, n_samples)."""
        mean, std = self.forward(x)
        eps = torch.randn(x.shape[0], n_samples, generator=generator)
        return mean[:, None] + std[:, None] * eps

    def log_prob(self, x: torch.Tensor, y: torch.Tensor):
        """Return log q_theta(y|x), shape (batch, n_samples)."""
        mean, std = self.forward(x)
        z = (y - mean[:, None]) / std[:, None]
        return -0.5 * z * z - torch.log(std[:, None]) - 0.5 * math.log(2.0 * math.pi)


class GaussianMixtureTeacher:
    """Fixed teacher p(y|x) = 0.5 N(x, s^2) + 0.5 N(x + separation, s^2)."""

    def __init__(self, separation: float = 3.0, sigma: float = 0.5):
        self.separation = float(separation)
        self.sigma = float(sigma)

    def centers(self, x: torch.Tensor):
        """Return teacher mode centers, shape (batch, 2)."""
        return torch.stack([x[:, 0], x[:, 0] + self.separation], dim=1)

    def sample(self, x: torch.Tensor, n_samples: int = 1, generator=None):
        """Return y ~ p(.|x), shape (batch, n_samples)."""
        batch = x.shape[0]
        centers = self.centers(x)
        comp = torch.randint(0, 2, (batch, n_samples), generator=generator)
        chosen = torch.gather(centers, 1, comp)
        return chosen + self.sigma * torch.randn(batch, n_samples, generator=generator)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor):
        """Return log p(y|x), shape (batch, n_samples)."""
        centers = self.centers(x)
        # (batch, n_samples, 2)
        z = (y[:, :, None] - centers[:, None, :]) / self.sigma
        log_components = (
            -0.5 * z * z
            - math.log(self.sigma)
            - 0.5 * math.log(2.0 * math.pi)
        )
        return torch.logsumexp(log_components + math.log(0.5), dim=-1)


def minillm_loss(student, teacher, x, n_samples=4, generator=None):
    """Reverse-KL on-policy distillation loss (MiniLLM, Eq. 1).

    Samples y from the student, then returns
        E_{y ~ q_theta}[log q_theta(y|x) - log p(y|x)].
    Minimizing this scalar is minimizing KL(q_theta || p).
    """
    y = student.sample(x, n_samples=n_samples, generator=generator)
    log_q = student.log_prob(x, y)
    log_p = teacher.log_prob(x, y)
    return (log_q - log_p).mean()


def forward_kl_loss(student, teacher, x, n_samples=4, generator=None):
    """Forward-KL KD baseline.

    Samples y from the teacher and returns -E_{y ~ p}[log q_theta(y|x)].
    This is maximum likelihood on teacher samples; it differs from
    KL(p || q_theta) only by the constant E_p[log p].
    """
    with torch.no_grad():
        y = teacher.sample(x, n_samples=n_samples, generator=generator)
    return -student.log_prob(x, y).mean()


def evaluate_teacher_logprob(student, teacher, x, n_samples=32, generator=None):
    """Average teacher log-density of student-generated responses (higher better)."""
    with torch.no_grad():
        y = student.sample(x, n_samples=n_samples, generator=generator)
        return teacher.log_prob(x, y).mean().item()


def evaluate_mode_accuracy(
    student, teacher, x, n_samples=32, tolerance=0.75, generator=None
):
    """Fraction of student samples within tolerance of any teacher mode."""
    with torch.no_grad():
        y = student.sample(x, n_samples=n_samples, generator=generator)
        centers = teacher.centers(x)
        distance = (y[:, :, None] - centers[:, None, :]).abs().min(dim=-1).values
        return (distance < tolerance).float().mean().item()
