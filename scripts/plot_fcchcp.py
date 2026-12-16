import numpy as np
import matplotlib.pyplot as plt

filename = "tmmc_eigenvector_seed_67/fcc_hcp_free_energy_results.npz"

with np.load(filename) as results:
    sweeps = results["sampled_sweeps"]
    entropy = -1e5 * results["delta_s_history"]

plt.plot(sweeps, entropy, label="Cumulative collection-matrix estimate")
plt.axhline(133, color="black", linestyle="--", label="Reference: 133 ± 3")
plt.axhspan(130, 136, color="grey", alpha=0.2)

plt.xlabel("Production sweeps")
plt.ylabel(r"$10^5(S_{\mathrm{FCC}}-S_{\mathrm{HCP}})/(Nk_B)$")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("entropy_plot.png", dpi=300)
plt.show()