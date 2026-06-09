#NGOC HUAN LE
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# ========================== Question 1 ==========================
def subsample_image(input_image, samp_factor):
    """
    Subsample an image by the factors
    Parameters:
    input_image:numpy array of the image
    samp_factor:factors to subsample (2,4,8)
    Returns:
    sub_image:numpy array of the subsampled image
    """
    #original dims
    height_origin, width_origin = input_image.shape
    #apply average blur to remove high frequency components
    kernel_size = 2 * samp_factor + 1
    blurred_image = cv2.blur(input_image, (kernel_size, kernel_size))
    #subsampled image
    new_height = height_origin // samp_factor
    new_width = width_origin // samp_factor
    sub_image = np.zeros((new_height, new_width), dtype=input_image.dtype)
    for i in range(new_height):
         for j in range(new_width):
             sub_image[i, j] = blurred_image[i * samp_factor, j * samp_factor]

    return sub_image


def resize_image_to_original(image_sub, original_size):
    """
    Resize a subsample image to original size use interpolation nearest
    Parameters:
    image_sub: numpy array of subsampled image
    original_size: original image size
    Returns:
    resized_image: numpy array of the resized image
    """
    resized_image = cv2.resize(image_sub, (original_size[1], original_size[0]),interpolation=cv2.INTER_NEAREST)

    return resized_image



def calculate_image_sampling(image_name, input_image):
    """
    calculate complete image sampling process for factors 2, 4,8
    Parameters:
    image_name:string name of image
    input_image:numpy array of original image
    """
    print(f"\nImage sampling result for {image_name}")

    #Check original size
    origin_size = input_image.shape

    #Sampling factors
    sampling_factors = [2, 4, 8]

    #Subplot for results
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    fig.suptitle(f'Image sampling results: {image_name}', fontsize=15, y=1.0)

    #Show original images
    axes[0,0].imshow(input_image, cmap='gray')
    axes[0,0].set_title('Original 256x256', pad=10)
    axes[1,0].imshow(input_image, cmap='gray')
    axes[1,0].set_title('Original 256x256', pad=10)

    for i, factor in enumerate(sampling_factors):
        #Subsample the image
        subsampled_img = subsample_image(input_image, factor)
        new_size = subsampled_img.shape

        #Resize back to original size
        resized_img = resize_image_to_original(subsampled_img, origin_size)

        #Display subsampled image
        axes[0,i+1].imshow(subsampled_img, cmap='gray')
        axes[0,i+1].set_title(f'subsample {new_size[0]}x{new_size[1]}')

        #Display resized image
        axes[1,i+1].imshow(resized_img, cmap='gray')
        axes[1,i+1].set_title(f'resize to 256x256 (factor:{factor})')

        print(f"Factor {factor}:{origin_size} -> {new_size} -> {resized_img.shape}")

    plt.tight_layout()
    plt.show()


# ========================== Question 2 ==========================
def quantize_image(input_image, num_gray_levels):
    """
    Quantize an image to specified number of gray levels
    Parameters:
    input_image: numpy array of input image
    num_gray_levels: number of gray levels (128,32,8,2)
    Returns:
    quantized_image: numpy array of quantized image
    """
    quantization_step = 256//num_gray_levels

    #Calculate quantization
    quantized_image = (input_image//quantization_step)*quantization_step

    #Values not exceed 255
    quantized_image = np.clip(quantized_image,0,255)

    return quantized_image.astype(np.uint8)


def calculate_image_quantization(image_name, input_image):
    """
    Calculate image quantization for different gray levels
    Parameters:
    image_name: string name of the image
    input_image: numpy array of the original image
    """
    print(f"Image quantization results for {image_name}")

    #Set gray levels follow requirements
    gray_levels=[128, 32, 8, 2]

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle(f'Image quantization results: {image_name}', fontsize=15, y=1.0)
    fig.subplots_adjust(top=1.0)

    #Original image
    axes[0].imshow(input_image, cmap='gray')
    axes[0].set_title('original (L=256)')

    #Process each gray level
    for i,levels in enumerate(gray_levels):
        quantized_img = quantize_image(input_image, levels)

        #Display
        axes[i+1].imshow(quantized_img, cmap='gray')
        axes[i+1].set_title(f'Quantized (L={levels})')

        #Print statistics
        unique_values =len(np.unique(quantized_img))
        print(f"L={levels}: Unique gray levels = {unique_values}")

    plt.tight_layout()
    plt.show()


# ========================== Question 3 ==========================
def calculate_histogram(input_image):
    """
    calculate histogram of an image
    Parameters:
    input_image: numpy array the image
    returns:
    histogram: numpy array of histogram values
    """
    histogram = np.zeros(256, dtype=int)

    #Calculate histogram
    for pixel_value in input_image.flatten():
        histogram[pixel_value] += 1

    return histogram


def calculate_CDF(histogram):
    """
    Calculate CDF from histogram
    parameters:
    histogram: numpy array of histogram values
    returns:
    cdf: numpy array of cumulative distribution values
    """
    #calculate CDF sum
    cdf = np.cumsum(histogram)
    return cdf


def calculate_histogram_equalization(input_image):
    """
    calculate histogram equalization on image
    Parameters:
    input_image: numpy array represent the image
    Returns:
    equalized_image: numpy array of the equalized image
    transform_function: numpy array of the transformation function
    """
    height,width = input_image.shape
    total_pixels = height*width
    original_hist = calculate_histogram(input_image)

    #Calculate CFD
    cdf = calculate_CDF(original_hist)

    transform_function = np.round((cdf / total_pixels) *255).astype(np.uint8)
    #apply transformation to create equalized image
    equalized_image = np.zeros_like(input_image)
    for i in range(height):
        for j in range(width):
            equalized_image[i,j] = transform_function[input_image[i, j]]

    return equalized_image, transform_function


def test_histogram_equalization():
    """
    Test histogram equalization with 5x5 image
    """
    print("Test htistogram equalization with 5x5 image")

    test_img = np.array([
        [50, 55, 60, 60, 80],
        [50, 55, 80, 70, 50],
        [60, 61, 62, 63, 64],
        [70, 65, 50, 70, 70],
        [80, 85, 85, 90, 100]], dtype=np.uint8)

    print("Original test image:")
    print(test_img)

    #calculate histogram equalization
    equalized_test, transform_func = calculate_histogram_equalization(test_img)

    print("Equalized test image:")
    print(equalized_test)

    #Calculate histograms
    original_hist = calculate_histogram(test_img)
    equalized_hist = calculate_histogram(equalized_test)

    #Show only non-zero histogram values
    print("Original histogram:")
    for i in range(256):
        if original_hist[i] > 0:
            print(f"Gray level {i}: {original_hist[i]} pixels")

    print("Equalized histogram:")
    for i in range(256):
        if equalized_hist[i] > 0:
            print(f"Gray level {i}: {equalized_hist[i]} pixels")


def calculate_complete_histogram_equalization(image_name, input_image):
    """
    calculate complete histogram equalization

    Parameters:
    image_name: string name of image
    input_image: numpy array of original image
    """
    print(f"Histogram equalization results: {image_name}")

    #Histogram equalization
    equalized_image, transform_function = calculate_histogram_equalization(input_image)

    #Calculate histograms
    original_hist = calculate_histogram(input_image)
    equalized_hist= calculate_histogram(equalized_image)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'Histogram equalization results: {image_name}', fontsize=15, y=1.1)

    #Original image
    axes[0,0].imshow(input_image, cmap='gray')
    axes[0,0].set_title('Original image')

    #Equalized image
    axes[0,1].imshow(equalized_image, cmap='gray')
    axes[0,1].set_title('Equalized image')

    #Original histogram
    axes[1,0].bar(range(256), original_hist, width=1)
    axes[1,0].set_title('Original Histogram')
    axes[1,0].set_xlabel('Gray level')
    axes[1,0].set_ylabel('Frequency')
    axes[1,0].set_xlim([0, 255])

    #Equalized histogram
    axes[1,1].bar(range(256), equalized_hist, width=1)
    axes[1,1].set_title('Equalized histogram')
    axes[1,1].set_xlabel('Gray level')
    axes[1,1].set_ylabel('Frequency')
    axes[1,1].set_xlim([0, 255])

    plt.tight_layout()
    plt.show()

    original_mean = np.mean(input_image)
    original_std = np.std(input_image)
    equalized_mean = np.mean(equalized_image)
    equalized_std = np.std(equalized_image)

    print(f"Original image - Mean: {original_mean:.2f}, Std: {original_std:.2f}")
    print(f"Equalized image - Mean: {equalized_mean:.2f}, Std: {equalized_std:.2f}")


# ========================== Question 4 ==========================
def calculate_histogram_specification(input_image, target_histogram):
    """
    calculate histogram specification
    Parameters:
    input_image: numpy array of input image
    target_histogram: numpy array of target histogram
    Returns:
    specified_image: numpy array of the image with specified histogram
    """
    #1.Equalize input image:
    equalized_image, input_transform = calculate_histogram_equalization(input_image)

    #Target CDF:
    target_cdf = calculate_CDF(target_histogram).astype(np.float64)
    total_target = target_cdf[-1]
    target_transform = np.round((target_cdf / total_target) * 255).astype(np.uint8)

    #Inverse mapping:
    inverse_transform = np.searchsorted(target_transform, np.arange(256), side='left')
    inverse_transform = np.clip(inverse_transform, 0, 255).astype(np.uint8)

    #Apply
    specified_image = inverse_transform[equalized_image]

    return specified_image


def test_histogram_specification():
    """
    Test histogram specification with small test images
    """
    print("Testing histogram specifiction with test image")

    #test images
    input_test = np.array([
        [50, 60, 50, 50, 50],
        [80, 88, 80, 80, 80],
        [121, 122, 120, 120, 120],
        [165, 152, 160, 160, 160],
        [200, 210, 200, 212, 200]], dtype=np.uint8) # Scale up values
    target_test = np.array([
        [80, 90, 150, 150, 200],
        [113, 119, 150, 150, 100],
        [120, 100, 149, 150, 100],
        [120, 111, 150, 150, 200],
        [120, 111, 150, 150, 200]], dtype=np.uint8)

    print("Input test image:")
    print(input_test)
    print("Target test image:")
    print(target_test)

    #Calculate target histogram
    target_hist = calculate_histogram(target_test)

    #calculate histogram specification
    specified_result = calculate_histogram_specification(input_test, target_hist)

    print("Specified result image:")
    print(specified_result)


def calculate_complete_histogram_specification(input_name, input_image, target_name, target_image):
    """
    Calculate complete histogram specification
    Parameters:
    input_name: string name of the input image
    input_image: numpy array of the input image
    target_name: string name of the target image
    target_image: numpy array of the target image
    """
    print(f"Histogram Specification: {input_name} -> {target_name}")

    #Calculate target histogram
    target_histogram = calculate_histogram(target_image)
    #calculate histogram specification
    specified_image = calculate_histogram_specification(input_image, target_histogram)

    #Calculate histograms
    input_histogram = calculate_histogram(input_image)
    specified_histogram = calculate_histogram(specified_image)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'Histogram specification: {input_name} -> {target_name}', fontsize=15, y=1.0)


    #Images
    axes[0,0].imshow(input_image, cmap='gray')
    axes[0,0].set_title(f'Input image ({input_name})')

    axes[0,1].imshow(target_image, cmap='gray')
    axes[0,1].set_title(f'Target image ({target_name})')
    axes[0,2].imshow(specified_image, cmap='gray')
    axes[0,2].set_title('Specified result')
    axes[0,2].axis('off')


    #Histograms
    axes[1,0].bar(range(256), input_histogram, width=1)
    axes[1,0].set_title('Input histogram')
    axes[1,0].set_xlabel('Gray level')
    axes[1,0].set_ylabel('Frequency')
    axes[1,0].set_xlim([0,255])


    axes[1,1].bar(range(256), target_histogram, width=1)
    axes[1,1].set_title('Target histogram')
    axes[1,1].set_xlabel('Gray level')
    axes[1,1].set_ylabel('Frequency')
    axes[1,1].set_xlim([0,255])

    axes[1,2].bar(range(256), specified_histogram, width=1)
    axes[1,2].set_title('Specified histogram')
    axes[1,2].set_xlabel('Gray level')
    axes[1,2].set_ylabel('frequency')
    axes[1,2].set_xlim([0,255])


    plt.tight_layout()
    plt.show()


def load_and_preprocess_image(image_path):
    """
    Load image
    Parameters:
    image_path: string path to the image file
    Returns:
    processed_image: numpy array ofimage
    """
    #cv2.IMREAD_GRAYSCALE already convert to grayscale
    image_array = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    return image_array

def main():
    lenna_image = load_and_preprocess_image('./images/lenna.gif')
    peppers_image = load_and_preprocess_image('./images/peppers.gif')

    print("\nPart 1: Image sampling")
    calculate_image_sampling("Lenna", lenna_image)
    calculate_image_sampling("Peppers", peppers_image)

    print("\nPart 2: Image quantization")
    calculate_image_quantization("Lenna", lenna_image)
    calculate_image_quantization("Peppers", peppers_image)


    print("\nPart 3: Histogram equalization")
    boat_image = load_and_preprocess_image('./images/boat.gif')
    f16_image = load_and_preprocess_image('./images/f_16.gif')
    test_histogram_equalization() #Test
    calculate_complete_histogram_equalization("Boat", boat_image)
    calculate_complete_histogram_equalization("F-16", f16_image)

    print("\nPart 4: Histogram specification")
    sf_image = load_and_preprocess_image('./images/sf.gif')
    test_histogram_specification()
    calculate_complete_histogram_specification("Boat", boat_image, "SF", sf_image)
    calculate_complete_histogram_specification("F-16", f16_image, "Peppers", peppers_image)


# Run the main function
if __name__ == "__main__":
    main()
