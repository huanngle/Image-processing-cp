import numpy as np
import cv2
import matplotlib.pyplot as plt


def fft(data, nn, isign):
    n = nn << 1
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
    for i in range(N):
        row = np.zeros(2 * M+1, dtype=np.float32)
        row[1::2] = real_Fuv[i]
        row[2::2] = imag_Fuv[i]
        fft(row, M, isign)
        real_Fuv[i] = row[1::2]
        imag_Fuv[i] = row[2::2]
    for j in range(M):
        col = np.zeros(2 * N+1, dtype=np.float32)
        col[1::2] = real_Fuv[:, j]
        col[2::2] = imag_Fuv[:, j]
        fft(col, N, isign)
        real_Fuv[:, j] = col[1::2]
        imag_Fuv[:, j] = col[2::2]


def shift_to_center(image):
    N, M = image.shape
    x, y = np.ogrid[:N, :M]
    multiplier = ((-1) ** (x + y))
    return image * multiplier


def compute_spectrum(real_part, imag_part):
    magnitude = np.sqrt(real_part ** 2 + imag_part ** 2)
    return np.log(1 + magnitude)


def create_H_filter(kernel, P, Q):
    kh, kw = kernel.shape
    hp = np.zeros((P, Q), dtype=np.float32)
    hp[:kh, :kw] = kernel



    hp = np.roll(np.roll(hp, -(kh - 1) // 2, axis=0), -(kw - 1) // 2, axis=1)

    # Shift spectrum
    hp_centered = shift_to_center(hp)

    real_H = hp_centered.copy()
    imag_H = np.zeros((P, Q), dtype=np.float32)
    fft2D(P, Q, real_H, imag_H, -1)

    return real_H, imag_H

def freq_filter(image, H_real, H_imag):
    P, Q = image.shape

    # Bỏ shift_to_center (giống code 1)
    real_F = image.copy()
    imag_F = np.zeros((P, Q), dtype=np.float32)
    fft2D(P, Q, real_F, imag_F, -1)

    real_G = real_F * H_real - imag_F * H_imag
    imag_G = real_F * H_imag + imag_F * H_real

    fft2D(P, Q, real_G, imag_G, 1)
    real_G = real_G / (P * Q)

    return real_G


def spatial_filter(image, kernel):
    M, N = image.shape
    kh, kw = kernel.shape
    kernel_flipped = np.flip(np.flip(kernel, 0), 1)  
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
    result = np.zeros((M, N), dtype=np.float32)
    for i in range(M):
        for j in range(N):
            result[i, j] = np.sum(padded[i:i + kh, j:j + kw] * kernel_flipped)
    return result


def main():
    lenna = cv2.imread('lenna.gif', cv2.IMREAD_GRAYSCALE).astype(np.float32)
    M, N = lenna.shape

    sobel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)


    P = 2 ** int(np.ceil(np.log2(M + 3 - 1))) #M x m-1
    Q = 2 ** int(np.ceil(np.log2(N + 3 - 1))) #M x n-1

    #Padding
    f_padded = np.zeros((P, Q), dtype=np.float32)
    f_padded[:M, :N] = lenna

    #Multiply f_padded by (-1)^(x+y)
    f_padded_centered = shift_to_center(f_padded)

    #Forward FFT of image
    real_F = f_padded_centered.copy()
    imag_F = np.zeros((P, Q), dtype=np.float32)
    fft2D(P, Q, real_F, imag_F, -1)

    # pectrum of original image
    spec_orig = compute_spectrum(real_F, imag_F)

    # H filter
    H_real, H_imag = create_H_filter(sobel, P, Q)
    spec_H = compute_spectrum(H_real, H_imag)

    # Multiply F(u,v) * H(u,v)
    real_G = real_F * H_real - imag_F * H_imag
    imag_G = real_F * H_imag + imag_F * H_real

    # Inverse FFT
    fft2D(P, Q, real_G, imag_G, 1)
    real_G = real_G / (P * Q)
    imag_G = imag_G / (P * Q)

    # Multiply by (-1)^(x+y) to reverse centering
    result_freq_full = shift_to_center(real_G)

    # Crop to original size
    result_freq = result_freq_full[:M, :N]

    # Compute spectrum of frequency result
    result_freq_cent = shift_to_center(result_freq)
    real_freq = result_freq_cent.copy()
    imag_freq = np.zeros((M, N), dtype=np.float32)
    fft2D(M, N, real_freq, imag_freq, -1)
    spec_freq = compute_spectrum(real_freq, imag_freq)

    # Spatial filtering
    result_spatial = spatial_filter(lenna, sobel)

    # Compute spectrum of spatial result
    result_spatial_cent = shift_to_center(result_spatial)
    real_spatial = result_spatial_cent.copy()
    imag_spatial = np.zeros((M, N), dtype=np.float32)
    fft2D(M, N, real_spatial, imag_spatial, -1)
    spec_spatial = compute_spectrum(real_spatial, imag_spatial)

    # Display
    plt.figure(figsize=(16, 12))

    plt.subplot(2, 4, 1)
    plt.imshow(lenna, cmap='gray')
    plt.title('(a) Original image (Lenna)')
    plt.axis('off')

    plt.subplot(2, 4, 2)
    plt.imshow(spec_orig, cmap='gray')
    plt.title('(b) Fourier spectrum of (a)')
    plt.axis('off')

    plt.subplot(2, 4, 3)
    plt.imshow(sobel, cmap='gray')
    plt.title('(c) 3×3 Sobel kernel (vertical)')
    plt.axis('off')

    plt.subplot(2, 4, 4)
    plt.imshow(spec_H, cmap='gray')
    plt.title('(d) Fourier spectrum of H(u,v)')
    plt.axis('off')

    plt.subplot(2, 4, 5)
    plt.imshow(result_freq, cmap='gray')
    plt.title('(e) Result of frequency-domain filtering')
    plt.axis('off')

    plt.subplot(2, 4, 6)
    plt.imshow(spec_freq, cmap='gray')
    plt.title('(f) Fourier spectrum of (e)')
    plt.axis('off')

    plt.subplot(2, 4, 7)
    plt.imshow(result_spatial, cmap='gray')
    plt.title('(g) Result of spatial-domain convolution')
    plt.axis('off')

    plt.subplot(2, 4, 8)
    plt.imshow(spec_spatial, cmap='gray')
    plt.title('(h) Fourier spectrum of (g)')
    plt.axis('off')

    plt.tight_layout()
    plt.show()

    print(f"Mean abs diff: {np.abs(result_freq - result_spatial).mean():.6f}")
    print(f"Max abs diff: {np.abs(result_freq - result_spatial).max():.6f}")

if __name__ == '__main__':
    main()