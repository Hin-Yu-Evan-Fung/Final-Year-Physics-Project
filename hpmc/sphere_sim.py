from dataclasses import dataclass

import numpy as np

import hpmc
from hpmc.utils.lattice import generate_mixed_lattice


@dataclass
class SystemConfig:
    radius: float = 0.5
    rho: float = 0.7778
    nx: int = 6
    ny: int = 6
    nz: int = 6

    @property
    def pack_frac(self) -> float:
        return self.rho * np.sqrt(2) * (4 / 3) * np.pi * self.radius**3

    @property
    def n_particles(self) -> int:
        return self.nx * self.ny * self.nz


@dataclass
class LatticeConfig:
    sequence: str = "ABC"


def build_sphere_state(system: SystemConfig, lattice: LatticeConfig) -> hpmc.State:
    x, y, z, box = generate_mixed_lattice(
        system.pack_frac,
        system.radius,
        lattice.sequence,
        system.nx,
        system.ny,
        system.nz,
    )
    config = hpmc.SphereConfig(radius=system.radius)
    lattice_box = hpmc.Lattice.from_box_lengths(box[0], box[1], box[2])
    state = hpmc.State(config, lattice_box)
    state.set_coords(x, y, z)
    return state
