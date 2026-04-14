import numpy as np
import matplotlib.pyplot as plt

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



#------------------------------------------------------------------------------------------------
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
    
    g1, _ = fir_conv(in_img_array, Gx1, in_origin=np.array([0, 0]), mask_origin=mask_origin)  #calculate g1 'n' g2 images
    g2, _ = fir_conv(in_img_array, Gx2, in_origin=np.array([0, 0]), mask_origin=mask_origin)

   
    grad_magnitude = np.sqrt(g1**2 + g2**2)   #calc gradient matrix/image

    out_img_array = np.zeros_like(grad_magnitude, dtype=int)

    for i in range(grad_magnitude.shape[0]):
        for j in range(grad_magnitude.shape[1]):
            if grad_magnitude[i, j] >= thres:    #if grad bigger than threshold then it's an edge =1 
                out_img_array[i, j] = 1
            else:
                out_img_array[i, j] = 0

    return out_img_array
 
 




