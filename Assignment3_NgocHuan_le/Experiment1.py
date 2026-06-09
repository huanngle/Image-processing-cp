import numpy as np
import matplotlib.pyplot  as plt


def fft(data, nn, isign):
    """
    isgn = -1: Forward transform
    isgn = 1: Inverse transform
    """
    n = nn << 1  # n = 2*nn
    data = data.astype(np.float64, copy=False)

    j = 1
    for i in range(1, n+1, 2):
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
            wr = wtemp * wpr - wi * wpi + wr
            wi = wi * wpr + wtemp * wpi + wi
        mmax = istep


def fft2D(N, M, real_Fuv, imag_Fuv, isign):
    # FFT row
    for i in range(N):
        row = np.zeros(2 * M + 1, dtype=np.float64)
        row[1::2] = real_Fuv[i]
        row[2::2] = imag_Fuv[i]
        fft(row, M, isign)

        real_Fuv[i] = row[1::2]
        imag_Fuv[i] = row[2::2]

    # FFT col
    for j in range(M):
        col = np.zeros(2 * N + 1, dtype=np.float64)
        col[1::2] = real_Fuv[:, j]
        col[2::2] = imag_Fuv[:, j]
        fft(col, N, isign)

        real_Fuv[:, j] = col[1::2]
        imag_Fuv[:, j] = col[2::2]

def main():
    # ======== 1a ========
    print("a: DFT of [2, 3, 4, 4]")
    N = 4
    f = np.array([2, 3, 4, 4], dtype=np.float64)
    data1a = np.zeros(2 * N + 1, dtype=np.float64)
    data1a[1::2] = f
    data1a[2::2] = 0

    fft(data1a, N, -1) #forawdr FFT
    data1a[1:] /= N #/N

    F_real1a = data1a[1::2].copy()
    F_imag1a = data1a[2::2].copy()
    F_mag1a= np.sqrt(F_real1a ** 2 + F_imag1a ** 2)

    for u in range(N):
        real = F_real1a[u]
        imag = F_imag1a[u]
        print(f"F[{u}] = {real:.3f} + ({imag:.3f}j)")

    # Real part
    plt.figure(figsize=(12, 4))
    plt.suptitle('DFT of [2, 3, 4, 4]')
    plt.subplot(1, 3, 1)
    plt.stem(range(N), F_real1a)
    plt.title('Real')
    plt.xlabel('u')
    plt.ylabel('Real[F(u)]')
    plt.xticks(range(N))
    plt.grid()

    # Imaginary part
    plt.subplot(1, 3, 2)
    plt.stem(range(N), F_imag1a)
    plt.title('Imaginary')
    plt.xlabel('u')
    plt.ylabel('Imag[F(u)]')
    plt.xticks(range(N))
    plt.grid()

    # Magnitude
    plt.subplot(1, 3, 3)
    plt.stem(range(N), F_mag1a)
    plt.title('Magnitude')
    plt.xlabel('u')
    plt.ylabel('|F(u)|')
    plt.xticks(range(N))
    plt.grid()


    plt.tight_layout()
    plt.show()

    # Inverse FFT để verify
    data_inv = np.zeros(2 * N + 1, dtype=np.float64)
    data_inv[1::2] = F_real1a
    data_inv[2::2] = F_imag1a
    fft(data_inv, N, 1) # isign =1 : inverse

    print("Original:", f)
    print("Reconstructed:", data_inv[1::2])
# =============================================================
# =============================================================
# ================1b=============
    # b. Cos
    print("\nb. Cosine Wave, 8 cycles, 128 samples")
    N = 128
    u = 8
    x = np.arange(N)
    f_cos = np.cos(2 * np.pi * u * x / N)

    # Origin
    data1b = np.zeros(2 * N + 1, dtype=np.float64)
    data1b[1::2] = f_cos
    data1b[2::2] = 0
    fft(data1b, N, -1)
    data1b[1:] /= N

    #Plot origin
    plt.figure(figsize=(10, 3))
    plt.plot(x, f_cos, 'b-', linewidth=1.5)
    plt.title(f'f(x) = cos(2πux/N), u={u}, N={N}')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    #Not shift
    #Figure 1: 1b real, imag, magnetude, phase
    data1b = np.zeros(2 * N + 1, dtype=np.float64)
    data1b[1::2] = f_cos
    data1b[2::2] = 0 #imag = 0
    fft(data1b, N, -1)
    data1b[1:] /= N

    F_real1b = data1b[1::2].copy()
    F_imag1b = data1b[2::2].copy()

    #eliminate floating-point  errors
    threshold = 1e-8
    F_real1b[np.abs(F_real1b) < threshold] = 0
    F_imag1b[np.abs(F_imag1b) < threshold] = 0

    F_mag1b = np.sqrt(F_real1b ** 2 + F_imag1b ** 2)
    F_phase1b = np.arctan2(F_imag1b, F_real1b)

    plt.figure(figsize=(9, 7))
    plt.suptitle('1b. DFT of Cosine (Not shift)', fontsize=16)
    plt.subplot(2, 2, 1)
    plt.plot(F_real1b, linewidth=1.0)
    plt.title('Real Part')
    plt.grid(alpha=0.3)

    plt.subplot(2, 2, 2)
    plt.plot(F_imag1b, linewidth=1.0)
    plt.title('Imaginary Part')
    plt.grid(alpha=0.3)

    plt.subplot(2, 2, 3)
    plt.plot(F_mag1b, linewidth=1.0)
    plt.title('Magnitude')
    plt.grid(alpha=0.3)

    plt.subplot(2, 2, 4)
    plt.plot(F_phase1b, linewidth=1.0)
    plt.title('Phase (radians)')
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

    #After shift
    # ========= Figue2: 1b  real, imag, magnetude, phase
    f_shifted = f_cos * ((-1) ** x)
    data_shift1b = np.zeros(2 * N + 1, dtype=np.float64)
    data_shift1b[1::2] = f_shifted #real part
    data_shift1b[2::2] = 0 #imag part
    fft(data_shift1b, N, -1) #FFT forward
    data_shift1b[1:] /= N # /N

    F_real_s1b = data_shift1b[1::2].copy()
    F_imag_s1b = data_shift1b[2::2].copy()

    #eliminate floating-point  errors
    threshold = 1e-8
    F_real_s1b[np.abs(F_real_s1b) < threshold] = 0
    F_imag_s1b[np.abs(F_imag_s1b) < threshold] = 0

    F_mag_s1b = np.sqrt(F_real_s1b ** 2 + F_imag_s1b ** 2)
    F_phase_s1b = np.arctan2(F_imag_s1b, F_real_s1b)


    plt.figure(figsize=(9, 7))
    plt.suptitle('1b.DFT of Cosine×(-1)^x - After shift', fontsize=16)

    plt.subplot(2, 2, 1)
    plt.plot(F_real_s1b, linewidth=1.0)
    plt.title('Real Part')
    plt.grid(alpha=0.3)

    plt.subplot(2, 2, 2)
    plt.plot(F_imag_s1b, linewidth=1.0)
    plt.title('Imaginary Part')
    plt.grid(alpha=0.3)

    plt.subplot(2, 2, 3)
    plt.plot(F_mag_s1b, linewidth=1.0)
    plt.title('Magnitude (Centered Spectrum)')
    plt.grid(alpha=0.3)

    plt.subplot(2, 2, 4)
    plt.plot(F_phase_s1b, linewidth=1.0)
    plt.title('Phase (radians)')
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


    print(f"u = {u}")
    print(f"N = {N}")
    print(f"Frequency shift: N/2 = {N // 2}")


# =========================================================================
# =========================================================================
#===================1c=============
    #1c. Rectangular Function
    print("\n1c. Rectangular Function")
    f_rect = np.loadtxt('Rect_128.txt', dtype=np.float64)
    N = len(f_rect)
    x = np.arange(N)

    pulse_indices = np.where(f_rect == 1)[0]
    pulse_start = pulse_indices[0]
    pulse_end = pulse_indices[-1]
    pulse_width = pulse_end - pulse_start + 1
    pulse_center = (pulse_start + pulse_end) / 2

    print(f"Signal length N: {N}")
    print(f"Pulse start: x = {pulse_start}")
    print(f"Pulse end: x = {pulse_end}")
    print(f"Pulse width: {pulse_width} samples")
    print(f"Pulse center: x = {pulse_center}")
    print(f"Signal center: x = {N / 2}")

    print(f"f_rect[31] = {f_rect[31]}")
    print(f"f_rect[32] = {f_rect[32]}")
    print(f"f_rect[95] = {f_rect[95]}")
    print(f"f_rect[96] = {f_rect[96]}")

    # FIGURE 1: 1c Original =========
    data1c = np.zeros(2 * N + 1, dtype=np.float64)
    data1c[1::2] = f_rect #real part
    data1c[2::2] = 0 #imag part
    fft(data1c, N, -1) #Forward FFT
    data1c[1:] /= N #/N


    F_real1c = data1c[1::2].copy()
    F_imag1c = data1c[2::2].copy()

    F_mag1c = np.sqrt(F_real1c**2 + F_imag1c**2)
    F_phase1c = np.arctan2(F_imag1c, F_real1c)


    #Original
    plt.figure(figsize=(10, 3))
    plt.plot(x, f_rect, 'b-', linewidth=1.5)
    plt.title('Original Signal: Rect(x)')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    #Figure 1
    #Not shift, 1c real, imag, magnetude, phase
    plt.figure(figsize=(9, 7))
    plt.suptitle('1c.DFT of Rect(x) - not shift', fontsize=16)

    plt.subplot(2, 2, 1)
    plt.plot(F_real1c, linewidth=1.2)
    plt.title('Real Part')
    plt.grid(alpha=0.3)

    plt.subplot(2, 2, 2)
    plt.plot(F_imag1c, linewidth=1.2)
    plt.title('Imaginary Part')
    plt.grid(alpha=0.3)

    plt.subplot(2, 2, 3)
    plt.plot(F_mag1c, linewidth=1.2)
    plt.title('Magnitude')
    plt.grid(alpha=0.3)

    plt.subplot(2, 2, 4)
    plt.plot(F_phase1c, linewidth=1.2)
    plt.title('Phase (radians)')
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

    # =========================================
    #1c Figure 2: after shift
    #real, imag, magnetude, phase
    f_shifted = f_rect * ((-1) ** x)
    data_shift1c = np.zeros(2 * N + 1, dtype=np.float64)
    data_shift1c[1::2] = f_shifted
    data_shift1c[2::2] = 0
    fft(data_shift1c, N, -1)
    data_shift1c[1:] /= N

    F_real_s1c = data_shift1c[1::2].copy()
    F_imag_s1c = data_shift1c[2::2].copy()


    threshold_numerical = 1e-8
    F_real_s1c[np.abs(F_real_s1c) < threshold_numerical] = 0
    F_imag_s1c[np.abs(F_imag_s1c) < threshold_numerical] = 0

    F_mag_s1c= np.sqrt(F_real_s1c**2 + F_imag_s1c**2)
    F_phase_s1c = np.arctan2(F_imag_s1c, F_real_s1c)

    #plot
    plt.figure(figsize=(9, 7))
    plt.suptitle('1c.DFT of Rect(x) × (-1)^x – After shift', fontsize=16)

    plt.subplot(2, 2, 1)
    plt.plot(F_real_s1c, linewidth=1.2)
    plt.title('Real Part')
    plt.grid(alpha=0.1)

    plt.subplot(2, 2, 2)
    plt.plot(F_imag_s1c ,linewidth=1.2)
    plt.title('Imaginary Part')
    plt.grid(alpha=0.1)

    plt.subplot(2, 2, 3)
    plt.plot(F_mag_s1c, linewidth=1.2)
    plt.title('Magnitude (Centered Spectrum)')
    plt.grid(alpha=0.1)

    plt.subplot(2, 2, 4)
    plt.plot(F_phase_s1c, linewidth=1.2)
    plt.title('Phase (radians)')
    plt.grid(alpha=0.1)

    plt.tight_layout()
    plt.show()
    # =========================================

if __name__ == "__main__":
    main()