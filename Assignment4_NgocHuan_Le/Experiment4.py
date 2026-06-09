import numpy as np
import cv2
import matplotlib.pyplot as plt
from FFT import *

def box_muller(mu, sigma):
    u1 = np.random.uniform(0, 1)
    u2 = np.random.uniform(0, 1)
    z0 = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
    return mu + sigma * z0


def add_gaussian_noise(image, mu, sigma):
    M, N = image.shape
    noisy = np.zeros((M, N), dtype=np.float32)
    for i in range(M):
        for j in range(N):
            noise = box_muller(mu, sigma)
            noisy[i, j] = np.clip(image[i, j] + noise, 0, 255)
    return noisy


def create_motion_blur_filter(M, N, a, b, T):
    H_real = np.zeros((M, N), dtype=np.float32)
    H_imag = np.zeros((M, N), dtype=np.float32)

    center_u = M // 2
    center_v = N // 2

    for u in range(M):
        for v in range(N):
            u_centered = u - center_u
            v_centered = v - center_v

            term = np.pi * (u_centered * a + v_centered * b)

            if np.abs(term) < 1e-6:
                H_real[u, v] = T
                H_imag[u, v] = 0
            else:
                sinc = np.sin(term) / term
                H_real[u, v] = T * sinc * np.cos(term)
                H_imag[u, v] = -T * sinc * np.sin(term)

    return H_real, H_imag



def apply_degradation(image, H_real, H_imag):
    M, N = image.shape

    f_centered = shift_to_center(image)
    real_F = f_centered.copy()
    imag_F = np.zeros((M, N), dtype=np.float32)
    fft2D(M, N, real_F, imag_F, -1)

    real_G = real_F * H_real - imag_F * H_imag
    imag_G = real_F * H_imag + imag_F * H_real

    fft2D(M, N, real_G, imag_G, 1)
    real_G = real_G / (M * N)

    result = shift_to_center(real_G)
    return np.clip(result, 0, 255)


def inverse_filter(degraded, H_real, H_imag, radius):
    M, N = degraded.shape

    g_centered = shift_to_center(degraded)
    real_G = g_centered.copy()
    imag_G = np.zeros((M, N), dtype=np.float32)
    fft2D(M, N, real_G, imag_G, -1)

    real_F_est = np.zeros((M, N), dtype=np.float32)
    imag_F_est = np.zeros((M, N), dtype=np.float32)

    center_u = M // 2
    center_v = N // 2

    for u in range(M):
        for v in range(N):
            dist = np.sqrt((u - center_u) ** 2 + (v - center_v) ** 2)

            H_mag_sq = H_real[u, v] ** 2 + H_imag[u, v] ** 2

            if dist <= radius and H_mag_sq > 1e-6:
                denom = H_mag_sq
                real_F_est[u, v] = (real_G[u, v] * H_real[u, v] + imag_G[u, v] * H_imag[u, v]) / denom
                imag_F_est[u, v] = (imag_G[u, v] * H_real[u, v] - real_G[u, v] * H_imag[u, v]) / denom
            else:
                real_F_est[u, v] = 0
                imag_F_est[u, v] = 0

    fft2D(M, N, real_F_est, imag_F_est, 1)
    real_F_est = real_F_est / (M * N)

    result = shift_to_center(real_F_est)
    return np.clip(result, 0, 255)


def wiener_filter(degraded, H_real, H_imag, K):
    M, N = degraded.shape

    g_centered = shift_to_center(degraded)
    real_G = g_centered.copy()
    imag_G = np.zeros((M, N), dtype=np.float32)
    fft2D(M, N, real_G, imag_G, -1)

    real_F_est = np.zeros((M, N), dtype=np.float32)
    imag_F_est = np.zeros((M, N), dtype=np.float32)

    for u in range(M):
        for v in range(N):
            H_mag_sq = H_real[u, v] ** 2 + H_imag[u, v] ** 2
            denom = H_mag_sq + K

            if denom > 1e-10:
                H_conj_real = H_real[u, v]
                H_conj_imag = -H_imag[u, v]

                real_F_est[u, v] = (real_G[u, v] * H_conj_real - imag_G[u, v] * H_conj_imag) / denom
                imag_F_est[u, v] = (imag_G[u, v] * H_conj_real + real_G[u, v] * H_conj_imag) / denom

    fft2D(M, N, real_F_est, imag_F_est, 1)
    real_F_est = real_F_est / (M * N)

    result = shift_to_center(real_F_est)
    return np.clip(result, 0, 255)

def main():
    lenna = cv2.imread('lenna.gif', cv2.IMREAD_GRAYSCALE).astype(np.float32)
    M, N = lenna.shape

    a, b, T = 0.1, 0.1, 1
    H_real, H_imag = create_motion_blur_filter(M, N, a, b, T)

    blurred = apply_degradation(lenna, H_real, H_imag)

    noise_params = [(0, 1), (0, 10), (0, 100)]
    radius_values = [10, 40, 70, 85]
    K_values = [0.0001, 0.001, 0.01, 0.1]

    for idx, (mu, sigma) in enumerate(noise_params):
        print(f"\nProcessing noise: mu={mu}, sigma={sigma}")

        noisy_blurred = add_gaussian_noise(blurred, mu, sigma)

        fig = plt.figure(figsize=(14, 10))

        plt.subplot(3, 4, 1)
        plt.imshow(blurred, cmap='gray')
        plt.title('Motion Blurred')
        plt.axis('off')

        plt.subplot(3, 4, 2)
        plt.imshow(noisy_blurred, cmap='gray')
        plt.title(f'Blurred + Noise\n(μ={mu}, σ={sigma})')
        plt.axis('off')

        for i, radius in enumerate(radius_values):
            plt.subplot(3, 4, 5 + i)
            restored_inv = inverse_filter(noisy_blurred, H_real, H_imag, radius)
            plt.imshow(restored_inv, cmap='gray')
            plt.title(f'Inverse (r={radius})')
            plt.axis('off')

        for i, K in enumerate(K_values):
            plt.subplot(3, 4, 9 + i)
            restored_wiener = wiener_filter(noisy_blurred, H_real, H_imag, K)
            plt.imshow(restored_wiener, cmap='gray')
            plt.title(f'Wiener (K={K})')
            plt.axis('off')

        plt.tight_layout()
        plt.show()


if __name__ == '__main__':
    main()