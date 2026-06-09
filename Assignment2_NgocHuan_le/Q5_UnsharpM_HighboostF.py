#NGOC (HUAN) LE - Image processing

import cv2
import numpy as np
import matplotlib.pyplot as plt

def correlation(mask, image):
    """
    Performs correlation operation between mask and image.
    Input: mask (kernel), image (grayscale)
    Output: filtered image
    """
    mask_h, mask_w = mask.shape
    image_h, image_w = image.shape
    pad_height = mask_h // 2
    pad_width = mask_w // 2

    expand_image = np.pad(image, ((pad_height, pad_height), (pad_width, pad_width)),mode='constant', constant_values=0)
    result = np.zeros_like(image, dtype=np.float64)

    for i in range(image_h):
        for j in range(image_w):
            r = expand_image[i:i + mask_h, j:j + mask_w]
            result[i, j] = np.sum(r * mask)

    return result


def create_gaussian_filter_7x7():
    gauss_7 = np.array([
        [1, 1, 2, 2, 2, 1, 1],
        [1, 2, 2, 4, 2, 2, 1],
        [2, 2, 4, 8, 4, 2, 2],
        [2, 4, 8, 16, 8, 4, 2],
        [2, 2, 4, 8, 4, 2, 2],
        [1, 2, 2, 4, 2, 2, 1],
        [1, 1, 2, 2, 2, 1, 1]], dtype=np.float64)

    normalize_gauss_7 = gauss_7 / gauss_7.sum()
    return normalize_gauss_7

def apply_filter(image_gray, kernel):
    """
    Applies kernel to image using correlation.
    Input: grayscale image, kernel
    Output: filtered image (uint8)
    """
    img = image_gray.astype(np.float64)
    ker = kernel.astype(np.float64)
    out = correlation(ker, img)
    return out.astype(np.uint8)

def clip(arr, min_val=0, max_val=255):
    """Clip array values to [min_val, max_val]
    Input: arr (array), min_val (int), max_val (int)
    Output: clipped array (uint8)
    """
    arr = arr.copy()
    arr[arr < min_val] = min_val
    arr[arr > max_val] = max_val
    return arr.astype(np.uint8)

def unsharp_masking(image, smooth):
    """
    Sharpens image: output = original + (original - blurred).
    Input: original image, smoothed image
    Output: sharpened image
    """
    mask = image - smooth
    sharpened = image + mask
    return clip(sharpened, 0, 255)


def highboost_filtering(image, smooth, k):
    """
    Enhanced sharpening: output = original + k*(original - blurred).
    Input: original image, smoothed image, boost factor k
    Output: high-boost filtered image
    """
    mask = image - smooth
    sharpened = image + k * mask #k=1 it becomes unsharp masking
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def show_unsharp_results(name, orig, blur, sharp):
    plt.figure(figsize=(10, 3))
    plt.suptitle(f'{name} - Unsharp Masking (K=1)', fontsize=14)

    plt.subplot(1, 3, 1)
    plt.imshow(orig, cmap='gray')
    plt.title('Original')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(blur, cmap='gray')
    plt.title('Blurred (Gaussian 7x7)')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(sharp, cmap='gray')
    plt.title('Unsharp Masked')
    plt.axis('off')

    plt.tight_layout()
    plt.show()


def show_highboost_results(name, orig, k_values, results):
    n_results = len(k_values)
    plt.figure(figsize=(3 * (n_results + 1), 3))
    plt.suptitle(f'{name} - High-Boost Filtering', fontsize=14)

    plt.subplot(1, n_results + 1, 1)
    plt.imshow(orig, cmap='gray')
    plt.title('Original')
    plt.axis('off')

    for id, (k, result) in enumerate(zip(k_values, results), start=2):
        plt.subplot(1, n_results + 1, id)
        plt.imshow(result, cmap='gray')
        plt.title(f'K = {k}')
        plt.axis('off')

    plt.tight_layout()
    plt.show()


def run_sharpening(img_path, name, img_name):
    """
    Main pipeline: loads image, applies Gaussian blur, then performs
    unsharp masking (k=1) and highboost filtering (k>1).
    Input: image path, display name, output filename prefix
    Output: saves and displays all filtered results
    """
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE).astype(np.float64) #make sure not overflow when calculate

    gauss_7x7 = create_gaussian_filter_7x7()
    smooth = apply_filter(img, gauss_7x7)

    # Unsharp Masking (K=1)
    unsharp = unsharp_masking(img, smooth)
    show_unsharp_results(name, img.astype(np.uint8), smooth, unsharp)

    cv2.imwrite(f'./results/Q5_{img_name}_blurred.pgm', smooth)
    cv2.imwrite(f'./results/Q5_{img_name}_unsharp.pgm', unsharp)

    # High-Boost Filtering (K>1)
    k_values = [1.5, 2.0, 3.3, 7.9]
    highboost_results = []

    for k in k_values:
        result = highboost_filtering(img, smooth, k)
        highboost_results.append(result)
        cv2.imwrite(f'./results/Q5_{img_name}_highboost_k{k}.pgm', result)

    show_highboost_results(name, img.astype(np.uint8), k_values, highboost_results)


def main():
    run_sharpening('./images/lenna.gif', 'Lenna', 'lenna')
    run_sharpening('./images/f_16.gif', 'F-16', 'f16')


if __name__ == '__main__':
    main()