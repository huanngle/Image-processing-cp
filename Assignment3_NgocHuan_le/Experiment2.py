import numpy as np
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
            # Swap real parts
            data[i], data[j] = data[j], data[i]
            # Swap imag parts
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


def create_square_image(size, square_size):
    """Create image with centered square"""
    image = np.zeros((size, size))
    start = (size - square_size) // 2
    end = start + square_size
    image[start:end, start:end] = 255
    return image


def shift_image(image):
    """Apply (-1)^(x+y) to shift to center"""
    N, M = image.shape
    x, y = np.ogrid[:N, :M]
    multiplier = ((-1) ** (x + y))
    return image * multiplier


def run_experiment(square_size):
    size = 512

    # Create image
    image = create_square_image(size, square_size)

    # Compute DFT (unshifted)
    real_F = image.copy()
    imag_F = np.zeros((size, size))


    fft2D(size, size, real_F, imag_F, -1)
    real_F /= size
    imag_F /= size

    mag_unshifted = np.sqrt(real_F ** 2 + imag_F ** 2)

    # Compute DFT (centered) shift using (-1)^(x+y)
    image_shifted = shift_image(image)
    real_F_centered = image_shifted.copy()
    imag_F_centered = np.zeros((size, size))

    fft2D(size, size, real_F_centered, imag_F_centered, -1)
    real_F_centered /= size
    imag_F_centered /= size

    #compute log(1+|F(u,v)|)
    mag_centered = np.sqrt(real_F_centered ** 2 + imag_F_centered**2)
    c=1.0
    mag_centered_log = c*np.log(1 + mag_centered)
    return image, mag_unshifted, mag_centered, mag_centered_log


def main():
    # Run experiments
    print("Experiment 2a: 32×32 square")
    image_a, mag_unshifted_a, mag_a, mag_a_log = run_experiment(32)

    print("\nExperiment 2b: 64×64 square")
    image_b, mag_unshifted_b, mag_b,mag_b_log = run_experiment(64)

    print("\nExperiment 2c: 128×128 square")
    image_c, mag_unshifted_c, mag_c, mag_c_log = run_experiment(128)


    # Plot experiment 2a
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 4, 1)
    plt.imshow(image_a, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')

    plt.subplot(1, 4, 2)
    plt.imshow(mag_unshifted_a, cmap='gray')
    plt.title('Unshifted Spectrum')
    plt.axis('off')

    plt.subplot(1, 4, 3)
    plt.imshow(mag_a, cmap='gray')
    plt.title('Centered Spectrum')
    plt.axis('off')

    plt.subplot(1, 4, 4)
    plt.imshow(mag_a_log, cmap='gray')
    plt.title('Centered Spectrum Log')
    plt.axis('off')

    plt.suptitle('Experiment 2.a: 32×32 square')
    plt.tight_layout()
    plt.show()


    # Plot experiment 2b
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 4, 1)
    plt.imshow(image_b, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')

    plt.subplot(1, 4, 2)
    plt.imshow(mag_unshifted_b, cmap='gray')
    plt.title('Unshifted Spectrum')
    plt.axis('off')

    plt.subplot(1, 4, 3)
    plt.imshow(mag_b, cmap='gray')
    plt.title('Centered Spectrum')
    plt.axis('off')

    plt.subplot(1, 4, 4)
    plt.imshow(mag_b_log, cmap='gray')
    plt.title('Centered Spectrum Log')
    plt.axis('off')

    plt.suptitle('Experiment 2.b: 64×64 square')
    plt.tight_layout()
    plt.show()


    # Plot experiment 2c
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 4, 1)
    plt.imshow(image_c, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')

    plt.subplot(1, 4, 2)
    plt.imshow(mag_unshifted_c, cmap='gray')
    plt.title('Unshifted Spectrum')
    plt.axis('off')

    plt.subplot(1, 4, 3)
    plt.imshow(mag_c, cmap='gray')
    plt.title('Centered Spectrum')
    plt.axis('off')

    plt.subplot(1, 4, 4)
    plt.imshow(mag_c_log, cmap='gray')
    plt.title('Centered Spectrum Log')
    plt.axis('off')


    plt.suptitle('Experiment 2.c: 128×128 square')
    plt.tight_layout()
    plt.show()


    # Comparison
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(mag_a_log, cmap='gray')
    plt.title('2a: 32×32 square')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(mag_b_log, cmap='gray')
    plt.title('2b: 64×64 square')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(mag_c_log, cmap='gray')
    plt.title('2c: 128×128 square')
    plt.axis('off')

    plt.suptitle('Comparison: Centered Magnitude')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()