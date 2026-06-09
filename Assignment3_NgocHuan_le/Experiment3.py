import numpy as np
import cv2
import matplotlib.pyplot as plt

def fft(data, nn, isign):
    """
    isgn = -1: Forward transform
    isgn = 1: Inverse transform
    """
    n = nn << 1  # n = 2*nn
    data = data.astype(np.float32, copy=False)

    j = 1
    for i in range(1, n, 2):
        if j > i:
            data[i], data[j] = data[j], data[i]
            data[i + 1], data[j + 1] = data[j + 1], data[i + 1]
        m = nn
        while m >= 2 and j > m:
            j -= m
            m >>= 1
        j += m

    mmax = 2
    while n > mmax:
        istep = mmax << 1
        theta = isign * (2 * np.pi / mmax)
        wtemp = np.sin(0.5 * theta)
        wpr = -2.0 * wtemp * wtemp
        wpi = np.sin(theta)
        wr = 1.0
        wi = 0.0
        for m in range(1, mmax, 2):
            for i in range(m, n, istep):
                j = i + mmax
                tempr = wr * data[j] - wi * data[j + 1]
                tempi = wr * data[j + 1] + wi * data[j]
                data[j] = data[i] - tempr
                data[j + 1] = data[i + 1] - tempi
                data[i] += tempr
                data[i + 1] += tempi
            wtemp = wr
            wr = wr * wpr - wi * wpi + wr
            wi = wi * wpr + wtemp * wpi + wi
        mmax = istep


def fft2D(N, M, real_Fuv, imag_Fuv, isign):
    # FFT row
    for i in range(N):
        row = np.zeros(2 * M + 1, dtype=np.float32)
        row[1::2] = real_Fuv[i]
        row[2::2] = imag_Fuv[i]
        fft(row, M, isign)
        real_Fuv[i] = row[1::2]
        imag_Fuv[i] = row[2::2]

    # FFT col
    for j in range(M):
        col = np.zeros(2 * N + 1, dtype=np.float32)
        col[1::2] = real_Fuv[:, j]
        col[2::2] = imag_Fuv[:, j]
        fft(col, N, isign)
        real_Fuv[:, j] = col[1::2]
        imag_Fuv[:, j] = col[2::2]


def shift_to_center(image):
    """Apply (-1)^(x+y) to shift DC to center"""
    N, M = image.shape
    x, y = np.ogrid[:N, :M]
    multiplier = ((-1) ** (x + y))
    return image * multiplier


def main():
    # Load image
    image = cv2.imread("lenna.gif", cv2.IMREAD_GRAYSCALE)
    lenna = np.array(image, dtype=np.float32)
    N, M = lenna.shape
    print(f"Image size: {N}×{M}")

    # Apply shift before FFT
    lenna_shifted = shift_to_center(lenna)

    # Forward FFT
    real_FUV = lenna_shifted.copy()
    imag_FUV = np.zeros_like(lenna)
    fft2D(N, M, real_FUV, imag_FUV, -1)
    real_FUV = real_FUV / N
    imag_FUV = imag_FUV / N

    # Compute magnitude and phase
    mag = np.sqrt(real_FUV**2 + imag_FUV**2)
    phase = np.arctan2(imag_FUV, real_FUV)

    # Display magnitude spectrum with log scale
    mag_log = np.log(1 + mag)
    mag_log_display = (mag_log - mag_log.min()) / (mag_log.max() - mag_log.min()) * 255

    # ========3a: Zero phase, keep magnitude=========
    real_3a = mag.copy()
    img_3a = np.zeros_like(mag)

    # Inverse DFT
    fft2D(N, M, real_3a, img_3a, 1)
    result_3a = real_3a / N

    # Shift back (inverse shift)
    result_3a = shift_to_center(result_3a)

    # Rescale
    result_3a = (result_3a - result_3a.min()) / (result_3a.max() - result_3a.min()) * 255

    # ========3b: Unit magnitude, keep phase=========
    real_3b = np.cos(phase)
    img_3b = np.sin(phase)

    # Inverse DFT
    fft2D(N, M, real_3b, img_3b, 1)
    result_3b = real_3b / N

    # Shift back
    result_3b = shift_to_center(result_3b)

    # Rescale
    result_3b = (result_3b - result_3b.min()) / (result_3b.max() - result_3b.min()) * 255

    # ============ Visualization ============
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(lenna, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(mag_log_display, cmap='gray')
    plt.title('3a')
    plt.axis('off')


    plt.tight_layout()
    plt.show()

    # Result 3.b
    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(lenna, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(result_3b, cmap='gray')
    plt.title('3b: Original phase, magnitude = 1')
    plt.axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()