import numpy as np
import matplotlib.pyplot as plt

sobel_vertical = np.array([[-1, 0, 1],
                           [-2, 0, 2],
                           [-1, 0, 1]], dtype=np.float32)

# Direct FFT trên kernel 3x3 (không pad)
H = np.fft.fft2(sobel_vertical)

# Shift để zero freq ở giữa
H_shifted = np.fft.fftshift(H)

# Magnitude spectrum (log để dễ nhìn)
magnitude = np.log(1 + np.abs(H_shifted))

plt.imshow(magnitude, cmap='gray')
plt.title('Magnitude spectrum of 3x3 Sobel vertical kernel (direct FFT, no large padding)')
plt.axis('off')
plt.show()