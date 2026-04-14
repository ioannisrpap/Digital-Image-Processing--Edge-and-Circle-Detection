import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image


def fir_conv(
    in_img_array: np.ndarray,
    h: np.ndarray,
    in_origin: np.ndarray=None, #like constructor but for the case it isnt given to me
    mask_origin: np.ndarray=None #same 
) ->tuple[np.ndarray,np.ndarray]:
    
    img_h, img_w=in_img_array.shape 
    mask_h, mask_w=h.shape 
    
    if in_origin is None:
        in_origin = np.array([0, 0])
    if mask_origin is None:
        mask_origin = np.array([mask_h // 2, mask_w // 2])  # Center by default
    
    pad_top=mask_origin[0]
    pad_bottom=mask_h-mask_origin[0]-1    
    pad_left=mask_origin[1]
    pad_right=mask_w-mask_origin[1]-1  #Proved these are the 'least' padding needed in paper
    
    padded_img=np.pad(in_img_array,((pad_top,pad_bottom),(pad_left,pad_right)),mode='constant',constant_values=0)
    
    h_flipped=np.flip(np.flip(h,axis=0),axis=1) #First through one axis and then through the other (180deegres)
    
    out_img_array=np.zeros_like(in_img_array)  #make it ready but filled with 0's
    
    for i in range(img_h):
        for j in range(img_w):
            region=padded_img[i:i+mask_h,j:j+mask_w]
            out_img_array[i,j]=np.sum(region*h_flipped)
            
    out_origin=in_origin.copy()
    
    return out_img_array, out_origin 


#------------------------------------------------------------------------
def sobel_edge(in_img_array: np.ndarray, thres: float) -> np.ndarray:
   
    Gx1 = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ])

    Gx2 = np.array([
        [1, 2, 1],
        [0, 0, 0],
        [-1, -2, -1]
    ])

    mask_origin=np.array([1,1])
    
    g1, _ = fir_conv(in_img_array, Gx1, in_origin=np.array([0, 0]), mask_origin=mask_origin)
    g2, _ = fir_conv(in_img_array, Gx2, in_origin=np.array([0, 0]), mask_origin=mask_origin)

   
    grad_magnitude = np.sqrt(g1**2 + g2**2)

    out_img_array = np.zeros_like(grad_magnitude, dtype=int)

    for i in range(grad_magnitude.shape[0]):
        for j in range(grad_magnitude.shape[1]):
            if grad_magnitude[i, j] >= thres:
                out_img_array[i, j] = 1
            else:
                out_img_array[i, j] = 0

    return out_img_array
#-----------------------------------------------------------------------------------------------




def log_edge(in_img_array: np.ndarray, threshold: float) -> np.ndarray:
    h = np.array([
    [0, 0, -1, 0, 0],
    [0, -1, -2, -1, 0],
    [-1, -2, 16, -2, -1],
    [0, -1, -2, -1, 0],
    [0, 0, -1, 0, 0]
])
    filtered_img, _ = fir_conv(in_img_array, h) 
    zero_crossings = np.zeros_like(filtered_img, dtype=np.uint8)

    for i in range(1, filtered_img.shape[0] - 1):
        for j in range(1, filtered_img.shape[1] - 1):
            center = filtered_img[i, j]
            neighbors = [
                filtered_img[i-1, j-1], filtered_img[i-1, j], filtered_img[i-1, j+1],
                filtered_img[i, j-1],filtered_img[i, j+1],filtered_img[i+1, j-1],
                filtered_img[i+1, j], filtered_img[i+1, j+1],
            ]

            for n in neighbors:
                if center * n < 0 and abs(center - n) > threshold:   #Added threshold here as stated in the report
                    zero_crossings[i, j] = 1                         #if we set threshold=0 then it becomes the old version
                    break

    return zero_crossings

#__________________________________________________________________________________

def circ_hough(in_img_array, R_max, dim, V_min):
    bins_x, bins_y, bins_r = dim
    height, width = in_img_array.shape

    dx = width / bins_x
    dy = height / bins_y
    dr = R_max / bins_r

    H = np.zeros((bins_y, bins_x, bins_r), dtype=int)

    edge_points = np.argwhere(in_img_array == 1)

    for a_bin in range(bins_x):
        a = (a_bin + 0.5) * dx
        for b_bin in range(bins_y):
            b = (b_bin + 0.5) * dy

            for (y, x) in edge_points:
                dist = np.sqrt((x - a)**2 + (y - b)**2)
                r_bin = int(dist / dr)

                if 0 <= r_bin < bins_r:
                    H[b_bin, a_bin, r_bin] += 1

    centers = []
    radii = []

    for b_bin in range(bins_y):
        for a_bin in range(bins_x):
            for r_bin in range(bins_r):
                if H[b_bin, a_bin, r_bin] >= V_min:
                    a = (a_bin + 0.5) * dx
                    b = (b_bin + 0.5) * dy
                    r = (r_bin + 0.5) * dr
                    centers.append([a, b])
                    radii.append(r)

    return np.array(centers), np.array(radii)
#--------------------------------------------------------------------------------------

def load_grayscale_image(path: str, resize_shape=None) -> np.ndarray:  #function that converts to L as past homework
    img = Image.open(path).convert("L")                                #and also reshapes if needed(for Hough method)
    if resize_shape:
        img = img.resize(resize_shape, Image.BILINEAR)
    img_array = np.array(img).astype(float) / 255.0
    return img_array


def demo_log_no_threshold(gray_img):                    #Version with threshold=0 (Only detect zero-crossing no matter how big or small)
    log_img = log_edge(gray_img, threshold=0)  

    plt.figure(figsize=(6, 6))
    plt.imshow(log_img, cmap='gray')
    plt.title("LoG (no threshold)")
    plt.axis("off")
    plt.show()

def demo_sobel_thresholds(gray_img):
    thresholds = np.linspace(0.01, 0.5, 8)  
    edge_counts = []

    plt.figure(figsize=(16, 6)) 
    for i, t in enumerate(thresholds):
        edges = sobel_edge(gray_img, thres=t)
        edge_counts.append(np.sum(edges))

        plt.subplot(2, 4, i + 1)
        plt.imshow(edges, cmap='gray')
        plt.title(f"threshold={t:.2f}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

    plt.figure()
    plt.plot(thresholds, edge_counts, marker='o',color='crimson')
    plt.xlabel("Threshold")
    plt.ylabel("Number of edges detected")
    plt.title("Sobel")
    plt.grid()
    plt.show()



def demo_log_vs_sobel(gray_img):
    sobel_img = sobel_edge(gray_img, thres=0.2)
    log_img = log_edge(gray_img,threshold=0.8)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(sobel_img, cmap='gray')
    plt.title("Sobel")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(log_img, cmap='gray')    #perhaps besides positive-negative we should add a threshold for 
    plt.title("LoG")                    #absolute value of the difference of pos and negative 
    plt.axis("off")

    plt.tight_layout()
    plt.show()


def demo_circ_hough_fast(gray_img):
    small_img = load_grayscale_image("basketball_large.png", resize_shape=(96, 96))
    edge_img = sobel_edge(small_img, thres=0.1)

    R_max = 70.0                            #play with this value 
    bins_x, bins_y, bins_r = 16, 16, 10    #(and maybe with this)
    dim = (bins_x, bins_y, bins_r)
    V_vals = [650,700,750,800,850]          #and this (for the above Rmax and bins these values of V showed great diversity and 
                                            #had some differences in the results. Smaller V found too many circles and bigger found none)
    
    for V_min in V_vals:
        centers, radii = circ_hough(edge_img, R_max, dim, V_min)

        fig, ax = plt.subplots()
        ax.imshow(small_img, cmap='gray')

        for (a, b), r in zip(centers, radii):
            circ = Circle((a, b), r, edgecolor='magenta', facecolor='none', lw=2)
            ax.add_patch(circ)

        ax.set_title(f"V_min = {V_min}, {len(radii)} circles ")
        plt.axis("off")
        plt.show()


img_path = "basketball_large.png"
gray_img = load_grayscale_image(img_path, resize_shape=(256, 256))

demo_sobel_thresholds(gray_img)

demo_log_no_threshold(gray_img)

demo_log_vs_sobel(gray_img)

demo_circ_hough_fast(gray_img)

