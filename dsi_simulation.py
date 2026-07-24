'''
=========================================================================
  Simulation of Diffractive Shear Interferometry (DSI) for lensless
  extreme-ultraviolet imaging
=========================================================================
This script simulates and reconstructs the method described in:

    G. S. M. Jansen, A. C. C. de Beurs, X. Liu, K. S. E. Eikema, and
    S. Witte, "Diffractive shear interferometry for extreme ultraviolet
    high-resolution lensless imaging," Opt. Express 26, 12479-12489 (2018)

-------------------------------------------------------------------------
  What it does:
    Stage 1: build a synthetic complex-valued test object
              (amplitude + phase transmission function)
    Stage 2: simulate two mutually coherent, angularly sheared
              illumination beams and their far-field interference
              (paper Eq. 1-2)
    Stage 3: add Poisson + background + phase noise to the simulated
              shear-interferometry signal
    Stage 4: reconstruct the object using the DSI camera-plane
              constraint (paper Eq. 5-6) combined with an object-space
              support constraint (hybrid input-output)
    Stage 5: reconstruct the same (noisier, phase-less) object using
              standard single-beam coherent diffractive imaging (CDI)
              with a conventional Fienup HIO algorithm, for comparison
              -- this reproduces the qualitative comparison of Fig. 2
              in the paper (DSI vs. single-beam CDI accuracy/convergence)
    Stage 6: display and save results

-------------------------------------------------------------------------
  Notes on the implementation:
    - The lateral shear (angle alpha/2 between the two illumination
      beams) is implemented as an integer pixel shift in the far-field
      (Fourier/k-space) domain, since a plane-wave tilt in the object
      plane is equivalent to a translation of the far-field pattern
      (Fourier shift theorem).
    - The camera-plane update follows Eq. 6 of the paper: a relaxed,
      regularized division of the measured shear-interference signal by
      shifted copies of the current field estimate.
    - The object-plane update uses a finite-support constraint via the
      hybrid input-output (HIO) algorithm, the same family of
      constraints used in classical CDI phase retrieval.
-------------------------------------------------------------------------
  Author: adapted for Atiyeh Eyvazlou, based on Jansen et al. 2018
'''

import numpy as np
from scipy.fft import fft2, ifft2, fftshift, ifftshift
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# =========================================================================
# Parameters
# =========================================================================
N = 200                # grid size (pixels)
dk_shear_pix = 4        # lateral shear, in pixels, applied in k-space
n_iter = 300             # number of reconstruction iterations
beta_dsi = 0.9           # DSI camera-plane relaxation constant (paper's beta)
alpha_reg = 5e-2         # DSI regularization constant (paper's alpha)
hio_beta = 0.9            # HIO feedback parameter (object-space constraint)
photon_scale = 2e4          # controls simulated signal-to-noise ratio (peak photon counts)
bg_std = 10.0                 # camera background (read-out) noise, counts (paper uses ~10)
phase_noise_std = 0.03          # extra phase noise added to DSI signal


# =========================================================================
# Stage 1: synthetic complex-valued test object
# =========================================================================
def make_object(n):
    """Create a complex transmission object: amplitude mimics an
    isolated, partially transparent structure (loosely inspired by the
    'griffin' sample in the paper); phase mimics a smoothly varying
    optical path length across the same structure."""
    x = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(x, x)
    r2 = X ** 2 + Y ** 2

    amp = np.zeros((n, n))
    amp[r2 < 0.30 ** 2] = 1.0
    amp[(np.abs(X - 0.12) < 0.05) & (np.abs(Y) < 0.18)] = 0.35   # a "slit" of partial transmission
    amp[(np.abs(Y - 0.10) < 0.04) & (np.abs(X) < 0.22)] = 0.6    # a partial-transmission bar

    phase = 1.4 * np.exp(-r2 / 0.05) * (r2 < 0.30 ** 2)

    obj = amp * np.exp(1j * phase)
    support = r2 < 0.36 ** 2      # slightly larger than the true object, as in the paper
    return obj, amp, phase, support


obj, amp0, phase0, support = make_object(N)


# =========================================================================
# Helper: far-field / near-field propagation via FFT (Fraunhofer regime)
# =========================================================================
def far_field(field):
    return fftshift(fft2(ifftshift(field), norm='ortho'))


def near_field(spectrum):
    return fftshift(ifft2(ifftshift(spectrum), norm='ortho'))


def shift_k(F, shift_pix):
    """Shift a 2D far-field spectrum by an integer number of pixels
    along x -- equivalent to a linear phase ramp (plane-wave tilt) in
    the object plane, cf. Eq. 1 of the paper."""
    return np.roll(F, shift_pix, axis=1)


# =========================================================================
# Stage 2: simulate the two sheared beams and their interference (Eq. 1-2)
# =========================================================================
T = far_field(obj)                       # T(k), far field of the object

# Under shift_k(F, s)[k] = F[k - s]:
T_at_minus_dk = shift_k(T, dk_shear_pix)        # represents T(k - dk)
T_at_plus_dk = shift_k(T, -dk_shear_pix)         # represents T(k + dk)

M_true = T_at_plus_dk * np.conj(T_at_minus_dk)     # isolated interference term (Eq. 2/4)
I_cdi_true = np.abs(T) ** 2                           # single-beam CDI intensity, for comparison


# =========================================================================
# Stage 3: add realistic noise
# =========================================================================
def add_poisson_bg_noise(magnitude, photon_scale, bg_std):
    """bg_std is specified in photon counts (as in the paper's camera
    read-out noise), so its relative effect stays consistent regardless
    of the absolute normalization used for the field magnitudes."""
    peak = magnitude.max()
    scaled_counts = magnitude / peak * photon_scale
    noisy_counts = rng.poisson(scaled_counts).astype(float) + rng.normal(0, bg_std, magnitude.shape)
    noisy = np.clip(noisy_counts, 0, None) / photon_scale * peak
    return noisy


M_mag_noisy = add_poisson_bg_noise(np.abs(M_true), photon_scale, bg_std)
M_phase_noisy = np.angle(M_true) + rng.normal(0, phase_noise_std, M_true.shape)
M_meas = M_mag_noisy * np.exp(1j * M_phase_noisy)

I_cdi_meas = add_poisson_bg_noise(I_cdi_true, photon_scale, bg_std)


# =========================================================================
# Stage 4: DSI reconstruction (camera-plane constraint, paper Eq. 6)
# =========================================================================
def dsi_reconstruct(M, dk_pix, support, n_iter, beta, alpha, hio_beta, er_every=5):
    """er_every: every er_every-th iteration uses error-reduction (hard-zero
    outside support) instead of HIO, matching the paper's use of a
    combination of error reduction and hybrid input-output for best
    convergence."""
    E = np.sqrt(np.abs(M)).astype(complex) * np.exp(1j * 2 * np.pi * rng.random(M.shape))
    g_prev = near_field(E)

    err_camera = np.zeros(n_iter)
    err_support = np.zeros(n_iter)

    M_minus = np.roll(M, dk_pix, axis=1)     # M(k - dk)
    M_plus = np.roll(M, -dk_pix, axis=1)      # M(k + dk)

    for i in range(n_iter):
        E_minus2dk = np.roll(E, 2 * dk_pix, axis=1)     # E(k - 2dk)
        E_plus2dk = np.roll(E, -2 * dk_pix, axis=1)       # E(k + 2dk)

        term1 = M_minus * E_minus2dk / (np.abs(E_minus2dk) ** 2 + alpha ** 2)
        term2 = np.conj(M_plus) * E_plus2dk / (np.abs(E_plus2dk) ** 2 + alpha ** 2)

        E_new = (1 - beta) * E + (beta / 2) * (term1 + term2)
        err_camera[i] = np.sqrt(np.mean(np.abs(E_new - E) ** 2))
        E = E_new

        g = near_field(E)
        if i % er_every == 0:
            g_new = np.where(support, g, 0.0)              # error reduction
        else:
            g_new = np.where(support, g, g_prev - hio_beta * g)   # HIO
        err_support[i] = np.sqrt(np.mean((np.abs(g_new) - np.abs(g_prev)) ** 2))
        g_prev = g_new

        E = far_field(g_new)

    return g_new, err_camera, err_support


g_dsi, err_cam_dsi, err_sup_dsi = dsi_reconstruct(
    M_meas, dk_shear_pix, support, n_iter, beta_dsi, alpha_reg, hio_beta
)


# =========================================================================
# Stage 5: standard single-beam CDI reconstruction (Fienup HIO), for
# comparison with DSI -- reproduces the qualitative comparison in Fig. 2
# =========================================================================
def cdi_reconstruct(I_meas, support, n_iter, hio_beta, er_every=5):
    amp_meas = np.sqrt(np.clip(I_meas, 0, None))
    g = near_field(amp_meas * np.exp(1j * 2 * np.pi * rng.random(I_meas.shape)))
    g_prev = g.copy()
    err = np.zeros(n_iter)

    for i in range(n_iter):
        G = far_field(g)
        G_new = amp_meas * np.exp(1j * np.angle(G))
        g_full = near_field(G_new)
        if i % er_every == 0:
            g_new = np.where(support, g_full, 0.0)
        else:
            g_new = np.where(support, g_full, g_prev - hio_beta * g_full)
        err[i] = np.sqrt(np.mean((np.abs(g_new) - np.abs(g_prev)) ** 2))
        g_prev = g_new
        g = g_new

    return g, err


g_cdi, err_cdi = cdi_reconstruct(I_cdi_meas, support, n_iter, hio_beta)


# =========================================================================
# Reconstruction accuracy (paper's "RMS difference" metric, near-object region)
# =========================================================================
def rms_accuracy(recon, truth, support):
    a = np.abs(recon)
    b = np.abs(truth)
    a = a / a[support].max()
    b = b / b[support].max()
    return np.sqrt(np.mean((a[support] - b[support]) ** 2))


acc_dsi = rms_accuracy(g_dsi, obj, support)
acc_cdi = rms_accuracy(g_cdi, obj, support)

print("=" * 60)
print(" DSI simulation summary")
print("=" * 60)
print(f" Shear (pixels in k-space)     : {dk_shear_pix}")
print(f" Iterations                    : {n_iter}")
print(f" Simulated peak photon count   : {photon_scale}")
print(f" DSI reconstruction RMS error  : {acc_dsi:.4f}")
print(f" CDI reconstruction RMS error  : {acc_cdi:.4f}")
print(" -> lower RMS error = closer match to the true object")
print("=" * 60)


# =========================================================================
# Stage 6: display and save results
# =========================================================================
fig, axes = plt.subplots(3, 4, figsize=(14, 10), constrained_layout=True)

axes[0, 0].imshow(amp0, cmap='gray')
axes[0, 0].set_title('True object |amplitude|')
axes[0, 1].imshow(phase0, cmap='twilight')
axes[0, 1].set_title('True object phase')
axes[0, 2].imshow(np.log1p(np.abs(M_meas)), cmap='inferno')
axes[0, 2].set_title('Simulated DSI signal\n(log amplitude, noisy)')
axes[0, 3].imshow(np.angle(M_meas), cmap='twilight')
axes[0, 3].set_title('Simulated DSI signal\n(phase, noisy)')

axes[1, 0].imshow(np.abs(g_dsi), cmap='gray')
axes[1, 0].set_title(f'DSI reconstruction\n|amplitude|  (RMS={acc_dsi:.3f})')
axes[1, 1].imshow(np.angle(g_dsi) * support, cmap='twilight')
axes[1, 1].set_title('DSI reconstruction\nphase (within support)')
axes[1, 2].imshow(np.abs(g_cdi), cmap='gray')
axes[1, 2].set_title(f'Single-beam CDI\nreconstruction (RMS={acc_cdi:.3f})')
axes[1, 3].imshow(np.log1p(I_cdi_meas), cmap='inferno')
axes[1, 3].set_title('Simulated single-beam\nCDI intensity (noisy)')

axes[2, 0].plot(err_cam_dsi)
axes[2, 0].set_title('DSI camera-plane\nupdate magnitude')
axes[2, 0].set_xlabel('Iteration')

axes[2, 1].plot(err_sup_dsi, label='DSI')
axes[2, 1].plot(err_cdi, label='CDI')
axes[2, 1].set_title('Object-plane update\nmagnitude (convergence)')
axes[2, 1].set_xlabel('Iteration')
axes[2, 1].legend()

axes[2, 2].imshow(np.abs(obj) * support, cmap='gray')
axes[2, 2].set_title('Object support\n(finite-support constraint)')

axes[2, 3].bar(['DSI', 'CDI'], [acc_dsi, acc_cdi], color=['tab:blue', 'tab:orange'])
axes[2, 3].set_title('Final reconstruction\nRMS error (lower = better)')

for ax_row in axes:
    for ax in ax_row:
        if ax not in (axes[2, 1], axes[2, 3]):
            ax.axis('off')

import os

output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, 'dsi_simulation_results.png')

plt.savefig(output_path, dpi=150)
print(f"Saved figure to {output_path}")
