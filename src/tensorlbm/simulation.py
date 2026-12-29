"""Simple LBM simulation entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .constants import D2Q9
from .lattice import equilibrium, stream

# Pre-compute opposite directions for D2Q9
_D2Q9_C = D2Q9.c.to(dtype=torch.float64)
_D2Q9_OPPOSITE = torch.zeros(9, dtype=torch.int64)
for _i in range(9):
    _D2Q9_OPPOSITE[_i] = int(torch.argmin(((_D2Q9_C + _D2Q9_C[_i]) ** 2).sum(dim=1)))


class LBMSimulation:
    """Minimal D2Q9 BGK simulation on a 2D periodic domain.

    Long runs can be made restartable with :meth:`enable_checkpointing`, which
    attaches the MF-LBM-style job-status + wall-clock checkpoint state machine
    from :mod:`tensorlbm.job_checkpoint`.  The state machine is entirely optional
    and off by default, so plain ``LBMSimulation`` usage is unchanged.

    Parameters
    ----------
    nx, ny:
        Grid resolution.
    tau:
        Relaxation time.
    device:
        Device string (default ``"cpu"``).
    layout:
        Population storage layout: ``"dense"`` (default, ``(ny, nx, 9)``) or
        ``"lbt_aa"`` (LB-t A-A layout, backed by :class:`tensorlbm.aa_layout.AaPopulation`).
    """

    def __init__(
        self,
        nx: int = 64,
        ny: int = 32,
        tau: float = 0.6,
        device: str = "cpu",
        layout: str = "dense",
    ) -> None:
        if nx <= 0 or ny <= 0:
            raise ValueError(f"nx and ny must be positive integers (got nx={nx}, ny={ny})")
        if tau <= 0:
            raise ValueError(f"tau must be positive (got tau={tau})")
        self.nx = nx
        self.ny = ny
        self.tau = tau
        self.device = torch.device(device)
        self.layout = layout

        if layout == "dense":
            rho0 = torch.ones((ny, nx), dtype=torch.float32, device=self.device)
            u0 = torch.zeros((ny, nx, 2), dtype=torch.float32, device=self.device)
            self.f = equilibrium(rho0, u0)
            self._aa = None
            # Pre-compute solid mask for bounce-back
            self._solid = torch.zeros(ny, dtype=torch.bool, device=self.device)
            self._solid[0] = True
            self._solid[-1] = True
            self._opp = _D2Q9_OPPOSITE.to(device=self.device)
        elif layout == "lbt_aa":
            from .aa_layout import AaPopulation, equilibrium_d2q9

            self._aa = AaPopulation(nx=nx, ny=ny, nz=1, npop=1, dtype=np.float64)
            self._equilibrium_d2q9 = equilibrium_d2q9
            f0 = equilibrium_d2q9(
                np.ones((1, ny, nx, 1), dtype=np.float64),
                np.zeros((1, ny, nx, 1), dtype=np.float64),
                np.zeros((1, ny, nx, 1), dtype=np.float64),
            )
            self._aa.from_dense(f0)
            self.f = torch.tensor(
                self._aa.to_dense()[0, :, :, 0, :], dtype=torch.float32, device=self.device
            )
            # Pre-compute solid mask for bounce-back
            self._solid = torch.zeros(ny, dtype=torch.bool, device=self.device)
            self._solid[0] = True
            self._solid[-1] = True
            self._opp = _D2Q9_OPPOSITE.to(device=self.device)
        else:
            raise ValueError(f"Unknown layout: {layout!r}. Use 'dense' or 'lbt_aa'.")

        self.step_count = 0
        self.checkpoints: Any | None = None
        self.finished = False

    # -- restart support ------------------------------------------------------
    def enable_checkpointing(
        self,
        directory: str | Path,
        *,
        interval_hours: float = 1.0,
        max_steps: int | None = None,
        volume_interval: float | None = None,
        dual_backup: bool = True,
        force_restart: bool = False,
        clock=None,
    ):
        """Attach the job-status/checkpoint state machine and resume if asked to.

        Returns the :class:`tensorlbm.job_checkpoint.ResumeState`; when it is a
        resume, the populations and step counter are restored *before* the first
        new step, so no step is recomputed (MF-LBM ``continue`` path).
        """
        from .job_checkpoint import JobCheckpointManager

        manager = JobCheckpointManager(
            directory,
            interval_hours=interval_hours,
            max_steps=max_steps,
            volume_interval=volume_interval,
            dual_backup=dual_backup,
            config_signature={
                "nx": self.nx,
                "ny": self.ny,
                "tau": self.tau,
                "lattice": "D2Q9",
                "layout": self.layout,
            },
            **({} if clock is None else {"clock": clock}),
        )
        state = manager.begin(force_restart=force_restart)
        if state.resumed:
            self.f = state.fields["f"].to(device=self.f.device, dtype=self.f.dtype)
            self.step_count = state.step
        else:
            self.step_count = state.step
        self.checkpoints = manager
        self.finished = state.finished
        return state

    def run_with_checkpointing(self, steps: int) -> tuple[int, int]:
        """Advance up to ``steps`` new steps under the attached state machine.

        Returns ``(steps_executed, checkpoints_written)``.
        """
        if self.checkpoints is None:
            raise RuntimeError("enable_checkpointing() must be called first")
        from .job_checkpoint import run_with_checkpointing

        return run_with_checkpointing(self, steps, self.checkpoints)

    # -- physics --------------------------------------------------------------
    def macroscopic(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.layout == "dense":
            rho = self.f.sum(dim=-1)
            c = D2Q9.c.to(dtype=self.f.dtype, device=self.device)
            momentum = torch.einsum("...q,qa->...a", self.f, c)
            u = momentum / rho.unsqueeze(-1).clamp_min(1e-12)
            return rho, u
        else:
            # lbt_aa layout: _aa.to_dense() returns (nz, ny, nx, npop, 9)
            f_dense = self._aa.to_dense()  # (1, ny, nx, 1, 9)
            f_t = torch.tensor(f_dense[0, :, :, 0, :], dtype=torch.float32, device=self.device)
            rho = f_t.sum(dim=-1)
            c = D2Q9.c.to(dtype=f_t.dtype, device=self.device)
            momentum = torch.einsum("...q,qa->...a", f_t, c)
            u = momentum / rho.unsqueeze(-1).clamp_min(1e-12)
            return rho, u

    def step(self) -> None:
        if self.finished:
            raise RuntimeError("simulation already reached a terminal checkpoint state")
        if self.layout == "dense":
            rho, u = self.macroscopic()
            feq = equilibrium(rho, u)
            f_post_collision = self.f - (self.f - feq) / self.tau
            # Bounce-back at solid rows (y=0, y=ny-1)
            # f_post_collision shape: (ny, nx, 9)
            # For solid rows, swap populations with their opposites
            # f_post_collision[solid, :, :] shape: (2, nx, 9)
            # We need to swap the last axis (directions) according to _opp
            f_post_collision[self._solid, :, :] = f_post_collision[self._solid, :, :].index_select(
                2, self._opp
            )
            self.f = stream(f_post_collision)
        else:
            # lbt_aa layout: use AaPopulation methods
            rho, u = self.macroscopic()
            # Convert to float64 for AaPopulation arithmetic
            rho64 = rho.double().cpu().numpy()
            u64 = u.double().cpu().numpy()
            # Build f from current state
            f_dense = self._aa.to_dense()  # (1, ny, nx, 1, 9)
            f64 = f_dense[0, :, :, 0, :].astype(np.float64)  # (ny, nx, 9)
            # Collision
            feq64 = self._equilibrium_d2q9(rho64, u64[:, :, 0], u64[:, :, 1])
            f_post = f64 - (f64 - feq64) / self.tau
            # Bounce-back at solid rows (y=0, y=ny-1)
            # f_post shape: (ny, nx, 9)
            # For solid rows, swap populations with their opposites
            f_post[self._solid.numpy(), :, :] = np.take(
                f_post[self._solid.numpy(), :, :], _D2Q9_OPPOSITE.numpy(), axis=2
            )
            # Push: AaPopulation.push expects (nz, ny, nx, npop, 9)
            self._aa.push(f_post[np.newaxis, :, :, np.newaxis, :])
            # Update self.f
            self.f = torch.tensor(
                self._aa.to_dense()[0, :, :, 0, :], dtype=torch.float32, device=self.device
            )
        self.step_count += 1
        if self.checkpoints is not None:
            self.checkpoints.maybe_checkpoint(self.step_count, {"f": self.f})
            if self.checkpoints.should_stop(self.step_count):
                self.checkpoints.finish(
                    self.step_count,
                    status="reached_max_step",
                    reason=f"max_steps={self.checkpoints.policy.max_steps}",
                    fields={"f": self.f},
                )
                self.finished = True

    def run(self, steps: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
        for _ in range(steps):
            self.step()
        return self.macroscopic()
