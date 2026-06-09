#NGOC (HUAN) LE - Image processing

import cv2
import numpy as np
import matplotlib.pyplot as plt

def clip(arr, min_val=0, max_val=255):
    """
    Clip array values to valid pixel range
    Input: arr (numpy array), min_val (int), max_val (int)
    Output: clipped array as uint8
    """
    arr = arr.copy()
    arr[arr < min_val] = min_val
    arr[arr > max_val] = max_val
    return arr.astype(np.uint8)

def create_average_filter(size):
    """
    Create normalized averaging filter kernel
    Input: size (int) - kernel dimension
    Output: normalized kernel
    """
    filter = np.ones((size, size))
    filter_normalized = filter / (size*size)
    return filter_normalized

def average_filter(image_gray, kernel):
    """
    Apply averaging filter using correlation
    Input: image_gray (2D array), kernel (2D array)
    Output: filtered image
    """
    img = image_gray.astype(np.float64)
    ker = kernel.astype(np.float64)
    out = correlation(img, ker)
    return out

def create_gaussian_filter_7x7():
    """
    Create 7x7 Gaussian approximation kernel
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
    print(f'sum of weights: {np.sum(normalize_gauss_7):}')
    return normalize_gauss_7

def create_gauss_filter_15x15():
    """
    Create 15x15 Gaussian approximation kernel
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
        [6,8,10,13,15,17,19,19,19,17,15,13,11,8,6],
        [6,8,11,13,16,18,19,20,19,18,16,13,11,8,6],
        [6,8,10,13,15,17,19,19,19,17,15,13,11,8,6],
        [5,7,10,12,14,16,17,18,17,16,14,12,10,7,5],
        [5,7,9,11,13,14,15,16,15,14,13,11,9,7,5],
        [4,5,7,9,10,12,13,13,13,12,10,9,7,5,4],
        [3,4,6,7,9,10,11,11,11,10,9,7,6,4,3],
        [2,3,4,5,7,7,8,8,8,7,7,5,4,3,2],
        [2,2,3,4,5,5,6,6,6,5,5,4,3,2,2]
    ], dtype=np.float64)
    normalize_gauss_15 = gaussian_15 / gaussian_15.sum()
    print(f'sum of weights: {np.sum(normalize_gauss_15)}')
    return normalize_gauss_15

def correlation(image, mask):
    """
    Perform correlation operation with zero padding
    Input: image (2D array), mask (2D kernel)
    Output: correlated image (clipped to 0-255)
    """
    mask_h, mask_w = mask.shape
    image_h, image_w = image.shape
    pad_height = mask_h // 2
    pad_width = mask_w // 2

    expand_image = np.pad(image,((pad_height, pad_height),(pad_width, pad_width)), mode='constant', constant_values=0)
    mask = mask.astype(np.float64)
    result = np.zeros_like(image)
    for i in range(image_h):
        for j in range(image_w):
            r = expand_image[i:i+mask_h, j:j+mask_w] #extract matrix for calculating with mask
            result[i,j] = np.sum(r*mask)
    return clip(result)



def add_salt_pepper_noise(image_gray, percent):
    """
    Add salt & pepper noise to image
    Input: image_gray (2D array), noise percentage (float)
    Output: noisy image
    """
    noise_image = image_gray.copy() #make sure dont affect original image
    height, width = noise_image.shape

    num_noisy_pixels = int(round((percent / 100) *height*width)) #calculate number of noisy pixels

    noisy_id = np.random.choice(height*width, size=num_noisy_pixels, replace=False) #choose random pixels locaiotn with number of noise

    #half pepper half salt
    half = num_noisy_pixels // 2
    pepper_id = noisy_id[:half]
    salt_id = noisy_id[half:]

    pepper_rows, pepper_cols = pepper_id // width, pepper_id % width
    salt_rows, salt_cols = salt_id // width,  salt_id % width

    #gain values
    noise_image[pepper_rows, pepper_cols] = 0
    noise_image[salt_rows, salt_cols] = 255

    return noise_image

def median_filter(image_gray, size=7):
    """
    Apply median filter for noise reduction
    Input: image_gray (2D array), kernel size (int)
    Output: filtered image
    """
    half_size = size // 2
    padded_image = np.pad(image_gray, ((half_size, half_size), (half_size, half_size)), mode='constant', constant_values=0)
    height, width = image_gray.shape
    filtered_image = np.zeros_like(image_gray)

    for row in range(height):
        for col in range(width):
            #get a region from paded image
            region = padded_image[row:row+size, col:col+size]

            #flatten và sort
            pixels = region.flatten()
            pixels_sorted = np.sort(pixels, )

            #median
            median_id = len(pixels_sorted) // 2
            filtered_image[row, col] = pixels_sorted[median_id] #create new image with median value from paded image

    return filtered_image

def show_median_compare(name, percent, orig, noisy, med7, med15, avg7, avg15):
    plt.figure(figsize=(8,6))
    plt.suptitle(f'{name} -Salt & pepper {percent}%', fontsize=12)
    plt.subplot(2,3,1); plt.imshow(orig,cmap='gray'); plt.title('Original'); plt.axis('off')
    plt.subplot(2,3,4); plt.imshow(noisy,cmap='gray'); plt.title(f'Noisy ({percent}%)'); plt.axis('off')
    plt.subplot(2,3,5); plt.imshow(med7, cmap='gray'); plt.title('Median 7x7'); plt.axis('off')
    plt.subplot(2,3,2); plt.imshow(avg7,cmap='gray'); plt.title('Averaging 7x7');plt.axis('off')
    plt.subplot(2,3,6); plt.imshow(med15,cmap='gray'); plt.title('Median 15x15');plt.axis('off')
    plt.subplot(2,3,3); plt.imshow(avg15,cmap='gray'); plt.title('Averaging 15x15');plt.axis('off')
    plt.tight_layout();
    plt.show()

def run_median(img_path, name, image_name):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    for percent in [30, 50]:
        noisy = add_salt_pepper_noise(img, percent)
        #Using median filter
        med7  = median_filter(noisy, size=7)
        med15 = median_filter(noisy, size=15)
        #Using average filter
        a7  = average_filter(noisy, create_average_filter(7))
        a15 = average_filter(noisy, create_average_filter(15))
        show_median_compare(name, percent, img, noisy, med7, med15, a7, a15)
        cv2.imwrite(f'./results/Q3_{image_name}_noisy_{percent}.pgm', noisy)
        cv2.imwrite(f'./results/Q3_{image_name}_median7_{percent}.pgm',med7)
        cv2.imwrite(f'./results/Q3_{image_name}_median15_{percent}.pgm',med15)
        cv2.imwrite(f'./results/Q3_{image_name}_avg7_{percent}.pgm', a7)
        cv2.imwrite(f'./results/Q3_{image_name}_avg15_{percent}.pgm',a15)

def main():
    run_median('./images/lenna.gif', 'Lenna', 'lenna')
    run_median('./images/boat.gif',  'Boat',  'boat')

if __name__ == '__main__':
    main()