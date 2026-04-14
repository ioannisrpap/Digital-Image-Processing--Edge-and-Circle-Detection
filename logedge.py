import numpy as np 
import matplotlib.pyplot as plt

def fir_conv(in_img_array: np.ndarray, h: np.ndarray, in_origin: np.ndarray=None, mask_origin: np.ndarray=None) -> np.ndarray:
    img_h, img_w = in_img_array.shape
    mask_h, mask_w = h.shape
    
    if in_origin is None:
        in_origin = np.array([0, 0])
    if mask_origin is None:
        mask_origin = np.array([mask_h // 2, mask_w // 2])  # Center by default
    
    pad_top = mask_origin[0]
    pad_bottom = mask_h - mask_origin[0] - 1    
    pad_left = mask_origin[1]
    pad_right = mask_w - mask_origin[1] - 1  
    
    padded_img = np.pad(in_img_array, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant', constant_values=0)
    
    h_flipped = np.flip(np.flip(h, axis=0), axis=1)  # Flip the filter by 180 degrees
    
    out_img_array = np.zeros_like(in_img_array)  # Output initialized to zeros
    
    for i in range(img_h):
        for j in range(img_w):
            region = padded_img[i:i+mask_h, j:j+mask_w]
            out_img_array[i, j] = np.sum(region * h_flipped)
    
    return out_img_array

#-----------------------------------------------------------------

def log_edge(in_img_array: np.ndarray) -> np.ndarray:
    h = np.array([
    [0, 0, -1, 0, 0],
    [0, -1, -2, -1, 0],
    [-1, -2, 16, -2, -1],
    [0, -1, -2, -1, 0],
    [0, 0, -1, 0, 0]
])
    filtered_img = fir_conv(in_img_array, h)
    zero_crossings = np.zeros_like(filtered_img, dtype=int)

    for i in range(1, filtered_img.shape[0] - 1):
        for j in range(1, filtered_img.shape[1] - 1):
            center = filtered_img[i, j]
            neighbors = [filtered_img[i-1, j-1], filtered_img[i-1, j], filtered_img[i-1, j+1],filtered_img[i, j-1],filtered_img[i, j+1],
                filtered_img[i+1, j-1], filtered_img[i+1, j], filtered_img[i+1, j+1]]
            
            for n in neighbors:
                if center * n < 0:  
                    zero_crossings[i, j] = 1
                    break

    return zero_crossings


