import numpy as np
import cv2
import matplotlib.pyplot as plt
from FFT import *


def compute_spectrum(real_part, imag_part):
    magnitude = np.sqrt(real_part ** 2 + imag_part ** 2)
    return np.log(1 + magnitude)

def ideal_band_reject_filter(P, Q, D0, W):
    """
    Ideal Band-Reject Filter (circular ring)
    Reject frequencies in range [D0 - W/2, D0 + W/2]
    """
    H = np.ones((P, Q), dtype=np.float32)
    center_u = P // 2
    center_v = Q // 2

    for u in range(P):
        for v in range(Q):
            D = np.sqrt((u - center_u) ** 2 + (v - center_v) ** 2)

            # Reject if in band
            if D0 - W / 2 <= D <= D0 + W / 2:
                H[u, v] = 0

    return H


def butterworth_band_reject_filter(P, Q, D0, W, n=2):
    """
    Butterworth Band-Reject Filter (smooth transition)
    n: filter order (higher = sharper)
    """
    H = np.ones((P, Q), dtype=np.float32)
    center_u = P // 2
    center_v = Q // 2

    for u in range(P):
        for v in range(Q):
            D = np.sqrt((u - center_u) ** 2 + (v - center_v) ** 2)

            # Avoid division by zero
            if D == 0:
                H[u, v] = 1
            else:
                # Butterworth formula
                H[u, v] = 1.0 / (1.0 + ((D * W) / (D ** 2 - D0 ** 2)) ** (2 * n))

    return H


def gaussian_band_reject_filter(P, Q, D0, W):
    """
    Gaussian Band-Reject Filter (smooth transition)
    """
    H = np.ones((P, Q), dtype=np.float32)
    center_u = P // 2
    center_v = Q // 2

    for u in range(P):
        for v in range(Q):
            D = np.sqrt((u - center_u) ** 2 + (v - center_v) ** 2)

            # Gaussian formula
            if D != 0:
                H[u, v] = 1.0 - np.exp(-((D ** 2 - D0 ** 2) / (D * W)) ** 2)

    return H


def notch_reject_filter(P, Q, notch_positions, D0):
    """
    Notch reject filter - removes specific frequency spikes
    Input positions are EXACT positions, no automatic symmetry
    """
    H = np.ones((P, Q), dtype=np.float32)
    center_u = P // 2
    center_v = Q // 2

    for (u_notch, v_notch) in notch_positions:
        for u in range(P):
            for v in range(Q):
                # Distance from this notch position
                D = np.sqrt((u - center_u - u_notch) ** 2 + (v - center_v - v_notch) ** 2)

                if D <= D0:
                    H[u, v] = 0

    return H


def apply_frequency_filter(img, H_func, *args):
    """
    Apply frequency domain filter following standard steps
    """
    M, N = img.shape

    #Padding to P x Q
    P = 2 * M
    Q = 2 * N

    fp = np.zeros((P, Q), dtype=np.float32)
    fp[:M, :N] = img

    fp = shift_to_center(fp)

    # FFT
    real_F = fp.copy()
    imag_F = np.zeros_like(fp)
    fft2D(P, Q, real_F, imag_F, -1)

    # spectrum
    spectrum_F = compute_spectrum(real_F, imag_F)

    # Generate filter H size PxQ at (P/2, Q/2)
    H = H_func(P, Q, *args)

    # G(u,v) = H(u,v) * F(u,v)
    real_G = real_F * H
    imag_G = imag_F * H

    # Compute filtered spectrum for visualization
    spectrum_G = compute_spectrum(real_G, imag_G)

    # Compute IFFT
    fft2D(P, Q, real_G, imag_G, 1)

    # Multiply by (-1)^(x+y) again
    gp = shift_to_center(real_G)

    # Normalize
    gp/=(P * Q)

    imag_G[:] = 0

    #Extract M x N region from top-left
    g = gp[:M, :N]
    g = np.clip(g, 0, 255).astype(np.uint8)

    return g, H, spectrum_F, spectrum_G


def gaussian_filter_spatial(img, kernel):
    """Apply Gaussian filter in spatial domain"""
    M, N = img.shape
    kernel_size = kernel.shape[0]

    # Normalize kernel
    kernel = kernel / np.sum(kernel)

    pad = kernel_size//2
    img_padded = np.pad(img, pad, mode='constant', constant_values=0)
    result = np.zeros_like(img, dtype=np.float32)

    for i in range(M):
        for j in range(N):
            region = img_padded[i:i + kernel_size, j:j + kernel_size]
            result[i, j] = np.sum(region * kernel)

    return result.astype(np.uint8)


def main():
    # Read image
    img = cv2.imread('boy_noisy.gif', cv2.IMREAD_GRAYSCALE)


    M, N = img.shape
    img_float = img.astype(np.float32)

    print(f"Original image size: {M} x {N}")
    print(f"Padded size: {2 * M} x {2 * N}")

    # Compute original spectrum for reference
    P = 2 * M
    Q = 2 * N
    fp_original = np.zeros((P, Q), dtype=np.float32)
    fp_original[:M, :N] = img_float
    fp_original = shift_to_center(fp_original)
    real_F_orig = fp_original.copy()
    imag_F_orig = np.zeros_like(fp_original)
    fft2D(P, Q, real_F_orig, imag_F_orig, -1)
    spectrum_original = compute_spectrum(real_F_orig, imag_F_orig)


    # Method 1: Ideal Band-Reject Filter
    D0_band = np.sqrt(32**2 + 64**2)  # Center frequency to reject
    W_band = 14  # Bandwidth
    print(f"\nApplying ideal band reject filter with (D0={D0_band}, W={W_band})")
    img_band, H_band, _, spectrum_band = apply_frequency_filter(
        img_float, ideal_band_reject_filter, D0_band, W_band)

    # Method 2: Notch Filter
    notch_positions = [(-32, 64), (32, -64), (-32, -64), (32, 64)]
    D0_notch = 14
    print(f"Applying Notch Filter (D0={D0_notch}, positions={notch_positions})")
    img_notch, H_notch, _, spectrum_notch = apply_frequency_filter(
        img_float, notch_reject_filter, notch_positions, D0_notch)


    gauss_7 = np.array([
        [1, 1, 2, 2, 2, 1, 1],
        [1, 2, 2, 4, 2, 2, 1],
        [2, 2, 4, 8, 4, 2, 2],
        [2, 4, 8, 16, 8, 4, 2],
        [2, 2, 4, 8, 4, 2, 2],
        [1, 2, 2, 4, 2, 2, 1],
        [1, 1, 2, 2, 2, 1, 1]], dtype=np.float64)

    gaussian_15 = np.array([
        [2, 2, 3, 4, 5, 5, 6, 6, 6, 5, 5, 4, 3, 2, 2],
        [2, 3, 4, 5, 7, 7, 8, 8, 8, 7, 7, 5, 4, 3, 2],
        [3, 4, 6, 7, 9, 10, 11, 11, 11, 10, 9, 7, 6, 4, 3],
        [4, 5, 7, 9, 10, 12, 13, 13, 13, 12, 10, 9, 7, 5, 4],
        [5, 7, 9, 11, 13, 14, 15, 16, 15, 14, 13, 11, 9, 7, 5],
        [5, 7, 10, 12, 14, 16, 17, 18, 17, 16, 14, 12, 10, 7, 5],
        [6, 8, 10, 13, 15, 17, 19, 19, 19, 17, 15, 13, 10, 8, 6],
        [6, 8, 11, 13, 16, 18, 19, 20, 19, 18, 16, 13, 11, 8, 6],
        [6, 8, 10, 13, 15, 17, 19, 19, 19, 17, 15, 13, 10, 8, 6],
        [5, 7, 10, 12, 14, 16, 17, 18, 17, 16, 14, 12, 10, 7, 5],
        [5, 7, 9, 11, 13, 14, 15, 16, 15, 14, 13, 11, 9, 7, 5],
        [4, 5, 7, 9, 10, 12, 13, 13, 13, 12, 10, 9, 7, 5, 4],
        [3, 4, 6, 7, 9, 10, 10, 11, 10, 10, 9, 7, 6, 4, 3],
        [2, 3, 4, 5, 7, 7, 8, 8, 8, 7, 7, 5, 4, 3, 2],
        [2, 2, 3, 4, 5, 5, 6, 6, 6, 5, 5, 4, 3, 2, 2]
    ], dtype=np.float64)

    print("Applying Gaussian 7x7...")
    img_gaussian_7 = gaussian_filter_spatial(img, gauss_7)

    print("Applying Gaussian 15x15...")
    img_gaussian_15 = gaussian_filter_spatial(img, gaussian_15)

    fig = plt.figure(figsize=(15, 12))

    # Row 1: Band-reject
    plt.subplot(3, 3, 1)
    plt.imshow(spectrum_original, cmap='gray')
    plt.title('Original Spectrum')
    plt.axis('off')

    plt.subplot(3, 3, 2)
    plt.imshow(H_band, cmap='gray')
    plt.title(f'Band-Reject Filter\nD0={D0_band}, W={W_band}')
    plt.axis('off')

    plt.subplot(3, 3, 3)
    plt.imshow(spectrum_band, cmap='gray')
    plt.title('Spectrum After Band-Reject')
    plt.axis('off')

    # Row 2: Band-reject result + Notch
    plt.subplot(3, 3, 4)
    plt.imshow(img_band, cmap='gray')
    plt.title('Band-Reject Result')
    plt.axis('off')

    plt.subplot(3, 3, 5)
    plt.imshow(H_notch, cmap='gray')
    plt.title(f'Notch Filter\nD0={D0_notch}')
    plt.axis('off')

    plt.subplot(3, 3, 6)
    plt.imshow(spectrum_notch, cmap='gray')
    plt.title('Spectrum After Notch')
    plt.axis('off')

    # Row 3: Notch result + Spatial
    plt.subplot(3, 3, 7)
    plt.imshow(img_notch, cmap='gray')
    plt.title('Notch Filter Result')
    plt.axis('off')

    plt.subplot(3, 3, 8)
    plt.imshow(img_gaussian_7, cmap='gray')
    plt.title('Gaussian 7x7 Result\n(Spatial Domain)')
    plt.axis('off')

    plt.subplot(3, 3, 9)
    plt.imshow(img_gaussian_15, cmap='gray')
    plt.title('Gaussian 15x15 Result\n(Spatial Domain)')
    plt.axis('off')

    plt.tight_layout()
    plt.show()
    #test with band reject
    # D0_gauss = 71.55
    # W_gauss = 10
    # print(f"\nApplying Gaussian Band-Reject Filter (D0={D0_gauss}, W={W_gauss})...")
    # img_gauss, H_gauss, _, spectrum_gauss = apply_frequency_filter(
    #     img_float, gaussian_band_reject_filter, D0_gauss, W_gauss)
    #
    # fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    #
    # axes[0].imshow(spectrum_original, cmap='gray')
    # axes[0].set_title('1. Original Spectrum')
    # axes[0].axis('off')
    #
    # axes[1].imshow(spectrum_gauss, cmap='gray')
    # axes[1].set_title(f'2. Spectrum After Band-Reject\nD0={D0_gauss}, W={W_gauss}')
    # axes[1].axis('off')
    #
    # axes[2].imshow(img_gauss, cmap='gray')
    # axes[2].set_title('3. Gaussian Band-Reject Result')
    # axes[2].axis('off')
    # plt.show()
if __name__ == "__main__":
    main()