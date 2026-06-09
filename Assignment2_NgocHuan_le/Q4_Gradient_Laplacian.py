#NGOC (HUAN) LE - Image processing

import cv2
import numpy as np
import matplotlib.pyplot as plt

def correlation(mask, image):
    """Apply correlation operation between mask and image
    Input: mask (2D array), image (2D array)
    Output: filtered image (2D array)
    """

    mask_h, mask_w = mask.shape
    image_h, image_w = image.shape
    pad_height = mask_h // 2
    pad_width = mask_w // 2

    expand_image = np.pad(image, ((pad_height, pad_height), (pad_width, pad_width)),mode='constant', constant_values=0)
    mask = mask.astype('float64')
    result = np.zeros_like(image, dtype=np.float64)

    for i in range(image_h):
        for j in range(image_w):
            r = expand_image[i:i + mask_h, j:j + mask_w]
            result[i, j] = np.sum(r * mask)

    return result

#Clip to 0,255
def clip(arr, min_val=0, max_val=255):
    """Clip array values to [min_val, max_val]
    Input: arr (array), min_val (int), max_val (int)
    Output: clipped array (uint8)
    """
    arr = arr.copy()
    arr[arr < min_val] = min_val
    arr[arr > max_val] = max_val
    return arr.astype(np.uint8)


def normalize(arr, min_val=0, max_val=255):
    """
    Normalize array to [min_val, max_val] range
    Input:arr (array), min_val (int), max_val (int)
    Output: normalized array (uint8)
    """

    arr = arr.astype(np.float64)
    arr_min = np.min(arr)
    arr_max = np.max(arr)

    #Avoid divide cho 0
    if arr_max == arr_min:
        return np.full_like(arr, (min_val + max_val) // 2, dtype=np.uint8)

    #Scale về [min_val, max_val]
    normalized = (arr - arr_min) / (arr_max - arr_min)
    normalized = normalized * (max_val - min_val)

    return normalized.astype(np.uint8)

def create_prewitt_masks():
    prewitt_x = np.array([
        [-1,0,1],
        [-1,0,1],
        [-1,0,1]])

    prewitt_y = np.array([
        [-1,-1,-1],
        [0,0,0],
        [1,1,1]])
    return prewitt_x, prewitt_y


def create_sobel_masks():
    sobel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]])

    sobel_y = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]])

    return sobel_x, sobel_y


def create_laplacian_mask():
    laplacian = np.array([
        [0, 1, 0],
        [1, -4, 1],
        [0, 1, 0]])

    return laplacian

def apply_gradient_filter(image, mask_x, mask_y):
    """Compute gradient magnitude from x and y directional filters
    Input: image (2D array), mask_x (2D array), mask_y (2D array)
    Output: gx, gy, magnitude (normalized arrays)

    """
    gx = correlation(mask_x, image)
    gy = correlation(mask_y, image)

    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    normalize_gx = normalize(gx, 0, 255)
    normalize_gy = normalize(gy, 0, 255)
    normlaize_mag = normalize(magnitude, 0, 255)

    return normalize_gx, normalize_gy, normlaize_mag


def apply_laplacian(image, mask):
    """Apply Laplacian filter and sharpen image
    Input: image (2D array), mask (2D array)
    Output: laplacian result (normlaize), sharpened image
    """
    lap = correlation(mask, image)
    lap_display = normalize(lap, 0, 255)

    C = -1 #-1 if negative center, +1 positive center
    # Convert image to float64 before computing
    image_float = image.astype(np.float64)
    sharpened = image_float + C * lap
    sharpened = clip(sharpened, 0, 255)

    return lap_display, sharpened


def show_gradient_results(name, orig, gx, gy, mag, filter_name):
    plt.figure(figsize=(10, 3))
    plt.suptitle(f'{name} - {filter_name}', fontsize=14)

    plt.subplot(1, 4, 1)
    plt.imshow(orig, cmap='gray')
    plt.title('Original')
    plt.axis('off')

    plt.subplot(1, 4, 2)
    plt.imshow(gx, cmap='gray')
    plt.title('Gx (vertical edges)')
    plt.axis('off')

    plt.subplot(1, 4, 3)
    plt.imshow(gy, cmap='gray')
    plt.title('Gy (horizontal edges)')
    plt.axis('off')

    plt.subplot(1, 4, 4)
    plt.imshow(mag, cmap='gray')
    plt.title('Gradient Magnitude')
    plt.axis('off')

    plt.tight_layout()
    plt.show()


def show_laplacian_results(name, orig, lap, sharp):
    plt.figure(figsize=(10, 3))
    plt.suptitle(f'{name} - Laplacian', fontsize=14)

    plt.subplot(1, 3, 1)
    plt.imshow(orig, cmap='gray')
    plt.title('Original')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(lap, cmap='gray')
    plt.title('Laplacian')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(sharp, cmap='gray')
    plt.title('Sharpened')
    plt.axis('off')

    plt.tight_layout()
    plt.show()

def run_sharpen(img_path, name, img_name):
    """
    Main pipeline: applies edge detection (Prewitt, Sobel) and
    Laplacian sharpening to input image.
    Input: image path, display name, output filename prefix
    Output: saves and displays all edge detection and sharpening results
    """

    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    # Prewitt
    prewitt_x, prewitt_y = create_prewitt_masks()
    p_gx, p_gy, p_mag = apply_gradient_filter(img, prewitt_x, prewitt_y)
    show_gradient_results(name, img, p_gx, p_gy, p_mag, 'Prewitt')

    cv2.imwrite(f'./results/Q4_{img_name}_prewitt_gx.pgm', p_gx)
    cv2.imwrite(f'./results/Q4_{img_name}_prewitt_gy.pgm', p_gy)
    cv2.imwrite(f'./results/Q4_{img_name}_prewitt_mag.pgm', p_mag)

    # Sobel
    sobel_x, sobel_y = create_sobel_masks()
    s_gx, s_gy, s_mag = apply_gradient_filter(img, sobel_x, sobel_y)
    show_gradient_results(name, img, s_gx, s_gy, s_mag, 'Sobel')

    cv2.imwrite(f'./results/Q4_{img_name}_sobel_gx.pgm', s_gx)
    cv2.imwrite(f'./results/Q4_{img_name}_sobel_gy.pgm', s_gy)
    cv2.imwrite(f'./results/Q4_{img_name}_sobel_mag.pgm', s_mag)

    # Laplacian
    laplacian = create_laplacian_mask()
    lap_display, sharpened = apply_laplacian(img, laplacian)
    show_laplacian_results(name, img, lap_display, sharpened)

    cv2.imwrite(f'./results/Q4_{img_name}_laplacian.pgm', lap_display)
    cv2.imwrite(f'./results/Q4_{img_name}_sharpened.pgm', sharpened)

def main():
    run_sharpen('./images/lenna.gif', 'Lenna', 'lenna')
    run_sharpen('./images/sf.gif', 'SF', 'sf')

if __name__ == '__main__':
    main()