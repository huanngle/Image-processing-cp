import numpy as np
import cv2
import matplotlib.pyplot as plt
from FFT import fft2D, shift_to_center


def main():
    img = cv2.imread('boy_noisy.gif', cv2.IMREAD_GRAYSCALE)

    print(f"img.shape = {img.shape}")
    N, M = img.shape  # N=height, M=width
    print(f"N (height) = {N}, M (width) = {M}")

    img_float = img.astype(np.float32)

    # WITH PADDING
    print("\nPaded:")
    P, Q = 2 * N, 2 * M
    fp = np.zeros((P, Q), dtype=np.float32)
    fp[:N, :M] = img_float

    fp_shifted = shift_to_center(fp)
    real_F_pad = fp_shifted.copy()
    imag_F_pad = np.zeros_like(fp_shifted)
    fft2D(P, Q, real_F_pad, imag_F_pad, -1)
    spectrum_pad = np.log(1 + np.sqrt(real_F_pad ** 2 + imag_F_pad ** 2))

    peaks_pad = find_peaks(spectrum_pad, P, Q)
    print("Peaks with padding:")
    for u, v, mag in peaks_pad[:8]:
        print(f"({u},{v}) mag={mag:.2f}")

    # Visualize
    fig, axes = plt.subplots(1, 1, figsize=(12, 6))
    axes.imshow(spectrum_pad, cmap='gray')

    plt.tight_layout()
    plt.show()


def find_peaks(spectrum, height, width):
    """Find peaks in spectrum"""
    threshold = np.percentile(spectrum, 99)
    center_u, center_v = height // 2, width // 2

    peaks = []
    for u in range(height):
        for v in range(width):
            if spectrum[u, v] > threshold:
                u_rel = u - center_u
                v_rel = v - center_v
                if abs(u_rel) > 5 or abs(v_rel) > 5:  # Skip DC component
                    peaks.append((u_rel, v_rel, spectrum[u, v]))

    peaks.sort(key=lambda x: x[2], reverse=True)
    return peaks


if __name__ == "__main__":
    main()