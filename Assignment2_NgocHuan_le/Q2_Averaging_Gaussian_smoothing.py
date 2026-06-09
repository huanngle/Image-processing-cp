#NGOC (HUAN) LE - Image processing

import cv2
import numpy as np
import matplotlib.pyplot as plt

#=================Question 2==================
def create_average_filter(size):
    """
    Create averaging filter
    Input: size (int) - filter dimension
    Output: normalized filter (size x size)
    """
    filter = np.ones((size, size))
    filter_normalized = filter / (size*size)
    return filter_normalized

def create_gaussian_filter_7x7():
    """
    Create 7x7 Gaussian filter
    Input: None
    Output: normalized 7x7 Gaussian kernel
    """
    gauss_7 = np.array([
        [1,1,2,2,2,1,1],
        [1,2,2,4,2,2,1],
        [2,2,4,8,4,2,2],
        [2,4,8,16,8,4,2],
        [2,2,4,8,4,2,2],
        [1,2,2,4,2,2,1],
        [1,1,2,2,2,1,1]], dtype=np.float64)
    normalize_gauss_7 = gauss_7 / gauss_7.sum()
    print(f'sum of weights: {np.sum(normalize_gauss_7):.3f}') #check sum of mask weights
    return normalize_gauss_7

def create_gauss_filter_15x15():
    """
    Create 15x15 Gaussian filter
    Input: None
    Output: normalized 15x15 Gaussian kernel
    """
    gaussian_15 = np.array([
        [2,2,3,4,5,5,6,6,6,5,5,4,3,2,2],
        [2,3,4,5,7,7,8,8,8,7,7,5,4,3,2],
        [3,4,6,7,9,10,11,11,11,10,9,7,6,4,3],
        [4,5,7,9,10,12,13,13,13,12,10,9,7,5,4],
        [5,7,9,11,13,14,15,16,15,14,13,11,9,7,5],
        [5,7,10,12,14,16,17,18,17,16,14,12,10,7,5],
        [6,8,10,13,15,17,19,19,19,17,15, 13, 10, 8, 6],
        [6,8,11,13,16,18,19,20,19,18, 16, 13, 11, 8, 6],
        [6,8,10,13,15,17,19,19,19,17, 15, 13, 10, 8, 6],
        [5,7,10,12,14,16,17,18,17,16, 14, 12, 10, 7, 5],
        [5,7,9,11,13,14,15,16,15,14, 13, 11, 9, 7, 5],
        [4,5,7,9,10,12,13,13,13,12, 10, 9, 7, 5, 4],
        [3,4,6,7,9,10,10,11,10,10, 9, 7, 6, 4, 3],
        [2,3,4,5,7,7,8,8,8,7,7,5,4,3,2],
        [2,2,3,4,5,5,6,6,6,5,5,4,3,2,2]
    ], dtype=np.float64)
    normalize_gauss_15 = gaussian_15 / gaussian_15.sum()
    print(f'sum of weights: {np.sum(normalize_gauss_15):.3f}') #check sum of mask weights
    return normalize_gauss_15

def correlation(image, mask):
    """
    Apply correlation operation
    Input: image (2D array), mask (2D array)
    Output: filtered image (uint8)
    """
    mask_h, mask_w = mask.shape
    image_h, image_w = image.shape
    pad_height = mask_h // 2
    pad_width = mask_w // 2

    #padding the image for handling borders
    expand_image = np.pad(image,((pad_height, pad_height),(pad_width, pad_width)), mode='constant', constant_values=0)
    image_float = expand_image.astype(np.float64)
    mask = mask.astype(np.float64)

    result = np.zeros_like(image)

    for i in range(image_h):
        for j in range(image_w):
            r = image_float[i:i+mask_h, j:j+mask_w]
            result[i,j] = np.sum(r*mask)

    return result.astype(np.uint8)

def show_results_for_image(name, img, a7, a15, g7, g15):
    """
    Display comparison results
    Input: name (str), original and filtered images
    Output: matplotlib figure
    """
    plt.figure(figsize=(8,6))
    plt.suptitle(f'{name} smoothing results', fontsize=12)
    plt.subplot(2,3,1); plt.imshow(img,cmap='gray'); plt.title('Original');  plt.axis('off')
    plt.subplot(2,3,2); plt.imshow(a7,cmap='gray'); plt.title('Average filter 7x7'); plt.axis('off')
    plt.subplot(2,3,3); plt.imshow(a15,cmap='gray'); plt.title('Averaging filter 15x15'); plt.axis('off')
    plt.subplot(2,3,5); plt.imshow(g7,cmap='gray'); plt.title('Gaussian filter 7x7', pad=6);  plt.axis('off')
    plt.subplot(2,3,6); plt.imshow(g15,cmap='gray'); plt.title('Gaussian filter 15x15', pad=6);plt.axis('off')
    plt.tight_layout()
    plt.show()

def run_smoothing(img_path, name, save_name_img):
    """
    Run complete smoothing pipeline
    Input: img_path (str), name (str), save_name_img (str)
    Output: saved filtered images
    """
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    a7 = create_average_filter(7)
    a15 = create_average_filter(15)
    g7= create_gaussian_filter_7x7()
    g15 = create_gauss_filter_15x15()

    img_a7= correlation(img,a7)
    img_a15= correlation(img,a15)
    img_g7= correlation(img, g7)
    img_g15= correlation(img, g15)

    show_results_for_image(name, img, img_a7, img_a15, img_g7,img_g15)
    cv2.imwrite(f'./results/Q2_{save_name_img}_a7.pgm',img_a7)
    cv2.imwrite(f'./results/Q2_{save_name_img}_a15.pgm',img_a15)
    cv2.imwrite(f'./results/Q2_{save_name_img}_gauss7.pgm',img_g7)
    cv2.imwrite(f'./results/Q2_{save_name_img}_gauss15.pgm',img_g15)

def main():
    run_smoothing('./images/lenna.gif', 'Lenna', 'lenna')
    run_smoothing('./images/sf.gif', 'SF', 'sf')

if __name__ == '__main__':
    main()