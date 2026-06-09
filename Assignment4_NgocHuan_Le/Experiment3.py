import numpy as np
import cv2
import matplotlib.pyplot as plt
from FFT import *


def compute_spectrum(real_part, imag_part):
    """Computes log magnitude spectrum for visualization."""
    magnitude = np.sqrt(real_part ** 2 + imag_part ** 2)
    return np.log(1 + magnitude)


def homomorphic_filter_H(P, Q, D0, c, gamma_L, gamma_H):
    H = np.zeros((P, Q), dtype=np.float32)
    center_u, center_v = P // 2, Q // 2

    for u in range(P):
        for v in range(Q):
            D_sq = (u - center_u) ** 2 + (v - center_v) ** 2

            # Gaussian Low-Pass component
            GLP = np.exp(-c * D_sq / (D0 ** 2))

            # High-Pass component: H_HP = 1 - GLP
            H_HP = 1.0 - GLP

            # Homomorphic Filter
            H[u, v] = (gamma_H - gamma_L) * H_HP + gamma_L

    return H


def apply_homomorphic_filter(img, D0, c, gamma_L, gamma_H):
    """
    Apply the full Homomorphic Filtering process.
    """
    M, N = img.shape
    P, Q = 2 * M, 2 * N

    # Logarithm: z(x,y) = ln(f(x,y))
    z = np.log1p(img.astype(np.float32))

    # 2. Padding and Center Shift
    fp = np.zeros((P, Q), dtype=np.float32)
    fp[:M, :N] = z
    fp = shift_to_center(fp)

    #FFT: Z(u,v) = F{z(x,y)}
    real_Z = fp.copy()
    imag_Z = np.zeros_like(fp)
    fft2D(P, Q, real_Z, imag_Z, -1)



    spectrum_Z = compute_spectrum(real_Z, imag_Z) #spec before

    #Generate Filter H(u,v)
    H = homomorphic_filter_H(P, Q, D0, c, gamma_L, gamma_H)

    # Apply Filter: S(u,v) = H(u,v) * Z(u,v)
    real_S = real_Z * H
    imag_S = imag_Z * H

    spectrum_S = compute_spectrum(real_S, imag_S)  #Spec after filter

    #IFFT: s(x,y) = F^-1{S(u,v)}
    fft2D(P, Q, real_S, imag_S, 1)
    real_S = np.real(real_S)
    imag_S = np.zeros_like(imag_S)

    # 7. Reverse Center Shift and Normalization
    sp = shift_to_center(real_S)
    s = sp[:M, :N] / (P * Q)


    # Exponentiation: g(x,y) = exp(s(x,y))
    g = np.exp(s)

    g = np.clip(g, 0, 255).astype(np.uint8)

    return g, H, spectrum_Z, spectrum_S



# =========
def main():
    img = cv2.imread('girl.gif', cv2.IMREAD_GRAYSCALE)

    M, N = img.shape
    print(f"Original image size: {M} x {N}")

    D0_fixed = 1.8
    c_fixed = 1.0

    # (γL=0.5, γH=1.5)
    gamma_L1, gamma_H1 = 0.5, 1.5
    img_exp1, H_exp1, Z_exp1, S_exp1 = apply_homomorphic_filter(
        img, D0_fixed, c_fixed, gamma_L1, gamma_H1
    )

    # Decerease γL (γL=0.05, γH=1.5)
    gamma_L2, gamma_H2 = 0.1, 1.5
    img_exp2, H_exp2, Z_exp2, S_exp2 = apply_homomorphic_filter(
        img, D0_fixed, c_fixed, gamma_L2, gamma_H2
    )

    # boost γH (γL=0.5, γH=2.0) ---
    gamma_L3, gamma_H3 = 0.5, 2.0
    img_exp3, H_exp3, Z_exp3, S_exp3 = apply_homomorphic_filter(
        img, D0_fixed, c_fixed, gamma_L3, gamma_H3
    )

    fig = plt.figure(figsize=(18, 12))

    H_VMAX = 2.0
    H_VMIN = 0.0


    plt.subplot(3, 4, 1)
    plt.imshow(Z_exp1, cmap='gray')
    plt.title('Exp 1: Spectrum Z (Input)')
    plt.axis('off')

    plt.subplot(3, 4, 2)
    plt.imshow(H_exp1, cmap='gray', vmin=H_VMIN, vmax=H_VMAX)
    plt.title(f'Filter H1 (γL={gamma_L1}, γH={gamma_H1})')
    plt.axis('off')

    plt.subplot(3, 4, 3)
    plt.imshow(S_exp1, cmap='gray')
    plt.title('Spectrum Filtered S1')
    plt.axis('off')

    plt.subplot(3, 4, 4)
    plt.imshow(img_exp1, cmap='gray')
    plt.title('Result 1 (Baseline)')
    plt.axis('off')


    plt.subplot(3, 4, 5)
    plt.imshow(Z_exp2, cmap='gray')
    plt.title('Exp 2: Spectrum Z (Input)')
    plt.axis('off')

    plt.subplot(3, 4, 6)
    plt.imshow(H_exp2, cmap='gray', vmin=H_VMIN, vmax=H_VMAX)
    plt.title(f'Filter H2 (γL={gamma_L2}, γH={gamma_H2})')
    plt.axis('off')

    plt.subplot(3, 4, 7)
    plt.imshow(S_exp2, cmap='gray')
    plt.title('Spectrum Filtered S2')
    plt.axis('off')

    plt.subplot(3, 4, 8)
    plt.imshow(img_exp2, cmap='gray')
    plt.title('Result 2 (Lower γL)')
    plt.axis('off')


    plt.subplot(3, 4, 9)
    plt.imshow(Z_exp3, cmap='gray')
    plt.title('Exp 3: Spectrum Z (Input)')
    plt.axis('off')

    plt.subplot(3, 4, 10)
    plt.imshow(H_exp3, cmap='gray', vmin=H_VMIN, vmax=H_VMAX)
    plt.title(f'Filter H3 (γL={gamma_L3}, γH={gamma_H3})')
    plt.axis('off')

    plt.subplot(3, 4, 11)
    plt.imshow(S_exp3, cmap='gray')
    plt.title('Spectrum Filtered S3')
    plt.axis('off')

    plt.subplot(3, 4, 12)
    plt.imshow(img_exp3, cmap='gray')
    plt.title('Result 3 (Higher γH)')
    plt.axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
