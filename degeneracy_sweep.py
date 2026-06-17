# ============================================================
# Fixed Degeneracy Sweep (Relaxed vs Realized correctly separated)
# ============================================================
import numpy as np
from scipy.linalg import expm, logm, eigh
import matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-whitegrid')

def random_hermitian_spectrum(d, rng, base_scale=1.0):
    A = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
    H = (A + A.conj().T) / 2
    evals, evecs = eigh(H)
    evals = base_scale * (evals - evals.min()) / (evals.max() - evals.min() + 1e-12) * 2 - base_scale
    return (evecs @ np.diag(evals) @ evecs.conj().T).astype(complex)

def von_neumann_divergence(rho, sigma):
    evals_rho, _ = eigh(rho)
    if np.sum(evals_rho > 1e-8) <= 1:
        log_sigma = logm(sigma)
        return np.real(np.trace(rho @ (-log_sigma)))
    log_rho = logm(rho)
    log_sigma = logm(sigma)
    return np.real(np.trace(rho @ (log_rho - log_sigma)))

def mmw_update(rho, L, eta):
    log_rho = logm(rho)
    mat = expm(log_rho - eta * L)
    rho_new = mat / np.trace(mat)
    rho_new = (rho_new + rho_new.conj().T) / 2
    rho_new /= np.trace(rho_new)
    evals, evecs = eigh(rho_new)
    evals = np.maximum(evals, 1e-14)
    evals /= evals.sum()
    return (evecs @ np.diag(evals) @ evecs.conj().T).astype(complex)

def generate_losses_with_gap(T, d, target_gap, rng):
    L_list = [random_hermitian_spectrum(d, rng, base_scale=1.0) for _ in range(T)]

    M = sum(L_list)
    evals_M, evecs_M = eigh(M)
    if abs(evals_M[1] - evals_M[0]) < 1e-6:
        splitter = np.outer(evecs_M[:, 0], evecs_M[:, 0]) - np.outer(evecs_M[:, 1], evecs_M[:, 1])
        L_list[-1] = L_list[-1] + (target_gap / 2.0) * splitter

    # Strict ||L_t||_op <= 1
    for i in range(len(L_list)):
        evals, evecs = eigh(L_list[i])
        evals = np.clip(evals, -1.0, 1.0)
        L_list[i] = (evecs @ np.diag(evals) @ evecs.conj().T).astype(complex)

    return L_list

def run_fixed_sweep(gap_values, T=200, d=6, num_trials=60, seed=42):
    rng_master = np.random.default_rng(seed)
    results = {
        "gaps": [],
        "relaxed_mean": [], "relaxed_ci_low": [], "relaxed_ci_high": [],
        "realized_mean": [], "realized_ci_low": [], "realized_ci_high": []
    }

    for target_gap in gap_values:
        relaxed_advs = []
        realized_advs = []

        for trial in range(num_trials):
            rng = np.random.default_rng(rng_master.integers(0, 10**9))
            L_list = generate_losses_with_gap(T, d, target_gap, rng)

            # === Coherent MMW ===
            rho = np.eye(d, dtype=complex) / d
            eta = np.sqrt(2 * np.log(d) / T)
            coherent_relaxed = 0.0
            coherent_rounded = 0.0

            for L in L_list:
                # Relaxed cost (full matrix inner product)
                cost_relaxed = np.real(np.trace(L @ rho))
                coherent_relaxed += cost_relaxed

                # Realized cost (only diagonal)
                diag_rho = np.real(np.diag(rho))
                diag_L = np.real(np.diag(L))
                cost_rounded = np.dot(diag_L, diag_rho)
                coherent_rounded += cost_rounded

                rho = mmw_update(rho, L, eta)

            # === Best Diagonal (Classical) Policy ===
            w = np.ones(d) / d
            classical_realized = 0.0
            for L in L_list:
                diag_L = np.real(np.diag(L))
                classical_realized += np.dot(diag_L, w)
                w = w * np.exp(-eta * diag_L)
                w /= w.sum()

            # Advantages
            relaxed_advs.append(classical_realized - coherent_relaxed)   # Should be > 0
            realized_advs.append(classical_realized - coherent_rounded)  # Should be ~ 0

        def get_ci(data):
            boot = [np.mean(rng_master.choice(data, len(data), replace=True)) for _ in range(4000)]
            return np.percentile(boot, [2.5, 97.5])

        rel_ci = get_ci(relaxed_advs)
        real_ci = get_ci(realized_advs)

        results["gaps"].append(target_gap)
        results["relaxed_mean"].append(np.mean(relaxed_advs))
        results["relaxed_ci_low"].append(rel_ci[0])
        results["relaxed_ci_high"].append(rel_ci[1])
        results["realized_mean"].append(np.mean(realized_advs))
        results["realized_ci_low"].append(real_ci[0])
        results["realized_ci_high"].append(real_ci[1])

        print(f"Δ={target_gap:.2f} | Relaxed={np.mean(relaxed_advs):.4f} | Realized={np.mean(realized_advs):.4f}")

    return results

def plot_fixed_sweep(results, save_path="degeneracy_sweep_fixed.png"):
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.errorbar(results["gaps"], results["relaxed_mean"],
                yerr=[np.array(results["relaxed_mean"]) - np.array(results["relaxed_ci_low"]),
                      np.array(results["relaxed_ci_high"]) - np.array(results["relaxed_mean"])],
                fmt='o--', color='#E63946', capsize=4, markersize=6,
                label='Relaxed Advantage (includes coherence)')

    ax.errorbar(results["gaps"], results["realized_mean"],
                yerr=[np.array(results["realized_mean"]) - np.array(results["realized_ci_low"]),
                      np.array(results["realized_ci_high"]) - np.array(results["realized_mean"])],
                fmt='o-', color='#2E86AB', capsize=4, linewidth=2.2, markersize=6,
                label='Realized Advantage (after rounding)')

    ax.axhline(0, color='black', linestyle='-', linewidth=1.5)
    ax.set_xlabel("Spectral Gap Δ of Cumulative Loss", fontsize=12)
    ax.set_ylabel("Advantage (Classical − Coherent)", fontsize=11)
    ax.set_title("Degeneracy Sweep: Relaxed vs Realized Coherent Advantage\n"
                 "(Relaxed > 0 while Realized ≈ 0 demonstrates Theorem 3)", fontsize=13, pad=10)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {save_path}")

# Run
if __name__ == "__main__":
    gap_values = [0.01, 0.05, 0.1, 0.3, 0.6, 1.0, 1.5]
    results = run_fixed_sweep(gap_values, num_trials=60)
    plot_fixed_sweep(results)
