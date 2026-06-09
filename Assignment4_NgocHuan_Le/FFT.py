import numpy as np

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

def compute_spectrum(real_part, imag_part):
    """Computes log magnitude spectrum for visualization."""
    magnitude = np.sqrt(real_part ** 2 + imag_part ** 2)
    return np.log(1 + magnitude)