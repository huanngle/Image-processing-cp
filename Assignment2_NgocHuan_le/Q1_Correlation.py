#NGOC (HUAN) LE - Image processing
import cv2
import numpy as np
import matplotlib.pyplot as plt

#=====Question 1:correlation=====
def correlation(mask, image):
    """
    Performs spatial correlation between a mask and an image.
    Input:
        mask: 2D numpy array - pattern/kernel to search for
        image: 2D numpy array - grayscale image to search in
    Output:
        result: 2D numpy array (float64) - correlation values at each position
    """
    mask_h, mask_w = mask.shape
    image_h, image_w = image.shape
    pad_height = mask_h // 2
    pad_width = mask_w // 2

    #padding the image for handling borders
    expand_image = np.pad(image,((pad_height, pad_height),(pad_width, pad_width)), mode='constant', constant_values=0)

    #make sure change data type into float to not miss value
    mask_float = mask.astype(np.float64)
    image_float = expand_image.astype(np.float64)

    result = np.zeros((image_h, image_w), dtype=np.float64)
    #create new image have same size with ori image
    for i in range(image_h):
        for j in range(image_w):
            r = image_float[i:i+mask_h, j:j+mask_w] #crete a region on image which has size is equal to mask
            result[i,j] = np.sum(r*mask_float) #compute and assign reults to new image

    return result

def scale(image):
    """
    Scales image values to [0, 255] range for visualization.
    Input:
        image: 2D numpy array - image with any value range
    Output:
        scaled: 2D numpy array (uint8) - image scaled to [0, 255]
    """
    img_max = np.max(image)
    img_min = np.min(image)
    if img_max == img_min:
        return np.zeros_like(image, dtype=np.uint8)
    scaled = (image - img_min) / (img_max - img_min) * 255.0  #L-1 = 255
    return scaled.astype(np.uint8)


def points_above_threshold(corr_result, ratio):
    """
    Finds all points where correlation exceeds a threshold.
    Input:
        corr_result: 2D numpy array - correlation result
        ratio:threshold as ratio of maximum correlation (0-1)
    Output:
        list of tuples - [(row, col), ...] coordinates above threshold
    """
    threshold = ratio * np.max(corr_result)
    rows, cols = np.where(corr_result >= threshold)
    return list(zip(rows, cols))

# def get_topk_peaks(corr, k=10):
#     h, w = corr.shape
#     f_corr = corr.ravel()
#     id_sort_desc = np.argsort(-f_corr)
#     id_topk = id_sort_desc[:k] #K points have highest corr
#     topk_list_pts = []
#     for i in id_topk:
#         r = int(i // w)
#         c = int(i %  w)
#         topk_list_pts.append((r, c))
#
#     return topk_list_pts

def plot_corr_and_save(mask, image, corr_result):
    """
    Visualizes pattern,image,and correlation result
    Input:
        mask: 2D numpy array - pattern being searched
        image: 2D numpy array - original image
        corr_result: 2D numpy array  correlation result
    """
    corr_scale = scale(corr_result)
    plt.figure(figsize=(12, 4))
    plt.subplot(1,3,1); plt.imshow(mask,  cmap='gray'); plt.title('Pattern'); plt.axis('off')
    plt.subplot(1,3,2); plt.imshow(image, cmap='gray'); plt.title('Image');plt.axis('off')
    plt.subplot(1,3,3); plt.imshow(corr_scale, cmap='gray'); plt.title('Correlation'); plt.axis('off')
    plt.tight_layout(); plt.show()
    cv2.imwrite('./results/correlation_Q1.pgm', corr_scale)

def plot_points_on_correlation(corr_result, points):
    """
    Displays correlation result with detected points marked.
    Input:
        corr_result: 2D numpy array - correlation result
        points: list of tuples - [(row, col), ...] points to mark
    """
    corr_scale = scale(corr_result)
    rr = [r for r,_ in points]
    cc = [c for _,c in points]
    plt.figure(figsize=(6,5))
    plt.imshow(corr_scale, cmap='gray')
    plt.scatter(cc, rr, marker='o', edgecolors='blue', color='black')
    plt.title('correlation and points locations')
    plt.axis('off')
    plt.tight_layout()
    plt.show()


def main():
    mask_Q1 = cv2.imread('./images/Pattern.pgm', cv2.IMREAD_GRAYSCALE)
    image_Q1 = cv2.imread('./images/Image.pgm', cv2.IMREAD_GRAYSCALE)
    print(f"Pattern size: {mask_Q1.shape}")
    print(f"Image size: {image_Q1.shape}")

    correlation_Q1 = correlation(mask_Q1, image_Q1)
    plot_corr_and_save(mask_Q1, image_Q1, correlation_Q1)

    #find locations and plot them
    top_points_thr = points_above_threshold(correlation_Q1, ratio=0.55)
    print(f"Locations (row, col):")
    for i, (r, c) in enumerate(top_points_thr, 1):
        print(f"{i}. ({r}, {c})")

    # top_k_points = get_topk_peaks(correlation_Q1, 50)
    plot_points_on_correlation(correlation_Q1, top_points_thr)


if __name__ == '__main__':
    main()