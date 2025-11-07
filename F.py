# Iterative FFT-based equiripple FIR design (implementation of the paper's algorithm)
# This code implements the FFT-based POCS algorithm from "Equiripple FIR filter design by the FFT algorithm".
# It reproduces Example 1 (half-band-like lowpass) from the paper:
#   - Filter order: 11 (2N+1 = 11 -> N=5)
#   - Passband: 0 <= w <= 0.4*pi
#   - Stopband: 0.671*pi <= w <= pi
#   - Tolerances: delta_pass = delta_stop = 0.05
#
# The code will:
# 1) initialize a symmetric finite-support impulse response from the ideal frequency response
# 2) iterate: FFT -> enforce frequency bounds -> IFFT -> zero outside support -> symmetrize
# 3) stop when MSE between iterates is below tol or max iterations reached
# 4) plot the magnitude responses and print coefficients
#
# Requires numpy, scipy, matplotlib. No external web calls.
import numpy as np
from scipy.fft import fft, ifft, fftshift, ifftshift
from scipy.signal import remez, freqz
import matplotlib.pyplot as plt

# ------------------------- Parameters (Example 1) -------------------------
order = 11                 # filter length = 11 (2N+1)
N = (order - 1) // 2       # symmetric half-length (N=5)
M = 2048                   # FFT size (choose >> 10*N; large gives finer freq grid)
max_iters = 200
tol = 1e-8                 # MSE convergence tolerance
delta_p = 0.05             # passband tolerance
delta_s = 0.05             # stopband tolerance

# Frequency bands (angular frequencies)
w = np.linspace(0, 2*np.pi, M, endpoint=False)  # full 0..2pi grid
# Paper's example (converted):
# passband: 0 <= w <= 0.4*pi
# stopband: 0.671*pi <= w <= pi
passband = (w >= 0) & (w <= 0.4*np.pi)
# stopband contains both sides symmetric around pi: we'll mark stop region on [0,pi] and mirror for [-pi,0]
stopband = ( (w >= 0.671*np.pi) & (w <= np.pi) ) | ( (w >= (2*np.pi - np.pi)) & (w <= (2*np.pi - 0.671*np.pi)) )
# For simplicity, treat symmetrically across 0..2pi using the intervals above.

# Desired (ideal) frequency response Hid(w) -- zero-phase, real-valued
Hid = np.zeros_like(w)
Hid[passband] = 1.0
Hid[np.logical_and(w >= 2*np.pi - 0.4*np.pi, w <= 2*np.pi)] = 1.0  # mirror passband near 2pi

# Tolerance function Ed(w)
Ed = np.zeros_like(w)
Ed[passband] = delta_p
Ed[stopband] = delta_s

# ------------------------- Initialization -------------------------
# Start with inverse FT of Hid truncated to support I = {-N..N}
# Compute ideal impulse response via IFFT of Hid (note: Hid is defined on 0..2pi grid)
g_full = np.real(ifft(Hid))  # inverse DFT -> circular time samples length M
# Shift zero-phase center to index 0, then extract central 2N+1 samples
# because circular indexing: the zero lag corresponds to index 0
# For zero-phase symmetric filter we want coefficients for n = -N..N
# The mapping from DFT samples to sequence h[n] (with n from -M/2..M/2-1) is subtle;
# simpler: compute IFFT of fftshifted Hid to center DC in middle then extract
Hid_shifted = fftshift(Hid)  # shift to -pi..pi ordering
g_shifted = np.real(ifft(ifftshift(Hid_shifted)))  # inverse transform with centered frequencies
# center index corresponds to n=0 -> extract indices around center
center = M//2
h0 = np.zeros(2*N+1)
start = center - N
h0 = g_shifted[start:start + 2*N + 1].copy()

# ensure exact symmetry (floating rounding)
h0 = 0.5*(h0 + h0[::-1])

# iterates
h_k = h0.copy()
history_mse = []

# ------------------------- Iterations -------------------------
for k in range(max_iters):
    # build full-length symmetric sequence of length M from zero-phase h_k (support at -N..N)
    # place h_k at center of a length-M array (so that its zero-phase location corresponds to center)
    h_full = np.zeros(M)
    h_full[center - N : center + N + 1] = h_k  # put symmetric block centered

    # FFT -> frequency samples
    Hk = fft(h_full)

    # enforce frequency bounds (on real part because zero-phase desired real response)
    # take real part (imag should be ~0 since h_full is symmetric real)
    Hk_real = np.real(Hk)

    Gk = Hk_real.copy()
    upper = Hid + Ed
    lower = Hid - Ed
    Gk[Hk_real > upper] = upper[Hk_real > upper]
    Gk[Hk_real < lower] = lower[Hk_real < lower]
    # inside bounds: keep Hk_real; outside: clipped to bounds -> Gk

    # IFFT: form complex spectrum with enforced real part and zero imaginary part (zero-phase)
    Gk_complex = Gk.astype(np.complex128)
    gk_time = np.real(ifft(Gk_complex))

    # extract central support and zero outside support (projection onto finite support set)
    hk_plus1 = gk_time[center - N : center + N + 1].copy()

    # symmetrize to enforce h[n] = h[-n]
    hk_plus1 = 0.5*(hk_plus1 + hk_plus1[::-1])

    mse = np.mean((hk_plus1 - h_k)**2)
    history_mse.append(mse)

    h_k = hk_plus1

    if mse < tol:
        print(f'Converged in {k+1} iterations, MSE={mse:.3e}')
        break
else:
    print(f'Max iterations reached ({max_iters}). Last MSE={mse:.3e}')

# ------------------------- Results & Comparison -------------------------
h_final = h_k.copy()
print("\nFinal (zero-phase) filter coefficients (n = -N ... N):")
for i, val in enumerate(h_final):
    n = i - N
    print(f"h[{n:2d}] = {val:.9f}")

# Create full causal filter by delaying by N (optional)
h_causal = np.zeros(len(h_final))
h_causal = h_final[::-1]  # for plotting using freqz we'll use symmetric representation in freqz via 'h_final'

# Frequency response of final design
# build full-length time-domain array for FFT and evaluate magnitude on [0,pi]
h_full_final = np.zeros(M)
h_full_final[center - N : center + N + 1] = h_final
W = np.linspace(0, np.pi, 1024)
# compute frequency response via discrete-time FT using FFT interpolation
H_final = fft(h_full_final)
H_final = H_final[:M//2]  # 0..pi region
freqs = np.linspace(0, np.pi, M//2, endpoint=False)

# For comparison, get Parks-McClellan (remez) design (linear phase) if available
# remez in scipy uses normalized frequency [0,1] where 1 corresponds to Nyquist (pi rad/sample)
bands = [0, 0.4, 0.671, 1.0]  # normalized to Nyquist (1 -> pi)
desired = [1, 0]
try:
    b_remez = remez(order, bands, desired, fs=2)  # fs=2 means Nyquist at 1
    w_r, h_r = freqz(b_remez, worN=1024)
    remez_available = True
except Exception as e:
    print("Warning: remez design not available or failed:", e)
    remez_available = False

# Plot magnitude responses
plt.figure(figsize=(8, 5))
plt.title("Magnitude response: FFT-based iterative design (Example 1)")
plt.plot(freqs/np.pi, np.abs(H_final)[:len(freqs)], label='FFT-based iter')
if remez_available:
    plt.plot(w_r/np.pi, np.abs(h_r), label='Parks-McClellan (remez)', linestyle='--')
plt.xlabel('Normalized frequency (×π rad/sample)')
plt.ylabel('Magnitude')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# Plot MSE history
plt.figure(figsize=(6,3))
plt.semilogy(np.maximum(history_mse, 1e-20))
plt.title('MSE between iterates')
plt.xlabel('Iteration')
plt.ylabel('MSE (log scale)')
plt.grid(True)
plt.tight_layout()
plt.show()

# Save coefficients to file
import json, os
out_fname = '/mnt/data/equiripple_fft_design_coeffs_example1.json'
with open(out_fname, 'w') as f:
    json.dump({'order': order, 'N': int(N), 'h_zero_phase': h_final.tolist()}, f)
print(f"\nSaved coefficients to: {out_fname}")