import numpy as np
import cv2
import matplotlib.pyplot as plt
from FFT import *


def compute_spectrum(real_part, imag_part):
    magnitude = np.sqrt(real_part ** 2 + imag_part ** 2)
    return np.log(1 + magnitude)


def shift_to_center(image):
    N, M = image.shape
    x, y = np.ogrid[:N, :M]
    multiplier = ((-1) ** (x + y))
    return image * multiplier


def ideal_band_pass_filter(P, Q, D0, W):
    H = np.zeros((P, Q), dtype=np.float32)
    center_u = P // 2
    center_v = Q // 2

    for u in range(P):
        for v in range(Q):
            D = np.sqrt((u - center_u) ** 2 + (v - center_v) ** 2)

            if D0 - W / 2 <= D <= D0 + W / 2:
                H[u, v] = 1

    return H

def ideal_notch_pass_filter_multi(P, Q, nodes, W):
    H = np.zeros((P, Q), dtype=np.float32)
    center_u = P // 2
    center_v = Q // 2

    for u in range(P):
        for v in range(Q):
            for (u0, v0) in nodes:
                D1 = np.sqrt((u - center_u - u0) ** 2 + (v - center_v - v0) ** 2)
                D2 = np.sqrt((u - center_u + u0) ** 2 + (v - center_v + v0) ** 2)
                D3 = np.sqrt((u - center_u - u0) ** 2 + (v - center_v + v0) ** 2)
                D4 = np.sqrt((u - center_u + u0) ** 2 + (v - center_v - v0) ** 2)
                if D1 <= W/2 or D2 <= W/2 or D3 <= W/2 or D4 <= W/2:
                    H[u, v] = 1
                    break
    return H


def apply_frequency_filter(img, H_func, *args):
    M, N = img.shape

    #Padding to P x Q
    P = 2 * M
    Q = 2 * N

    fp = np.zeros((P, Q), dtype=np.float32)
    fp[:M, :N] = img

    # Multiply by (-1)^(x+y) to center spectrum
    fp = shift_to_center(fp)

    #  Compute FFT
    real_F = fp.copy()
    imag_F = np.zeros_like(fp)
    fft2D(P, Q, real_F, imag_F, -1)

    # Compute original spectrum for visualization
    spectrum_F = compute_spectrum(real_F, imag_F)

    # Generate filter H of size P x Q centered at (P/2, Q/2)
    H = H_func(P, Q, *args)

    # G(u,v) = H(u,v) * F(u,v)
    real_G = real_F * H
    imag_G = imag_F * H

    # Compute filtered spectrum for visualization
    spectrum_G = compute_spectrum(real_G, imag_G)

    # Step 7: Compute IFFT
    fft2D(P, Q, real_G, imag_G, 1)

    # Multiply by (-1)^(x+y) again
    gp = shift_to_center(real_G)

    # Normalize
    gp /= (P * Q)

    # Extract M x N region from top-left
    g = gp[:M, :N]
    g = np.clip(g, 0, 255).astype(np.uint8)

    return g, H, spectrum_F, spectrum_G


def main():
    img = cv2.imread('boy_noisy.gif', cv2.IMREAD_GRAYSCALE)
    M, N = img.shape
    img_float = img.astype(np.float32)

    P = 2 * M
    Q = 2 * N

    # Tính spectrum gốc
    fp_original = np.zeros((P, Q), dtype=np.float32)
    fp_original[:M, :N] = img_float
    fp_original = shift_to_center(fp_original)
    real_F_orig = fp_original.copy()
    imag_F_orig = np.zeros_like(fp_original)
    fft2D(P, Q, real_F_orig, imag_F_orig, -1)
    spectrum_original = compute_spectrum(real_F_orig, imag_F_orig)

    notch_nodes = [(32, 64), (32,-64)]
    W = 14
    img_noise, H_notch, _, spectrum_noise = apply_frequency_filter(
        img_float, ideal_notch_pass_filter_multi, notch_nodes, W
    )


    plt.figure(figsize=(10, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Original Noisy Image')
    plt.axis('off')

    plt.subplot(2, 2, 2)
    plt.imshow(spectrum_original, cmap='gray')
    plt.title('Original Spectrum')
    plt.axis('off')

    plt.subplot(2, 2, 3)
    plt.imshow(H_notch, cmap='gray')
    plt.title(f'Ideal Notch-Pass Filter\nNodes={len(notch_nodes)}, W={W}')
    plt.axis('off')

    plt.subplot(2, 2, 4)
    plt.imshow(img_noise, cmap='gray')
    plt.title('Extracted Noise Pattern')
    plt.axis('off')


    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()