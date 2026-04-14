import numpy as np 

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
    pad_right=mask_w-mask_origin[1]-1  #Proved these are the 'least' padding needed 
    
    padded_img=np.pad(in_img_array,((pad_top,pad_bottom),(pad_left,pad_right)),mode='constant',constant_values=0)
    #function np.pad automatically fills tto the shape we want by a constant value we set (here 0)
    
    h_flipped=np.flip(np.flip(h,axis=0),axis=1) #First through one axis and then through the other (180deegres)
    
    out_img_array=np.zeros_like(in_img_array)  #prepare it but filled with 0's
    
    for i in range(img_h):
        for j in range(img_w):
            region=padded_img[i:i+mask_h,j:j+mask_w]   #for this region (rectangle)
            out_img_array[i,j]=np.sum(region*h_flipped)   #multiply and then sum the products
            
    out_origin=in_origin.copy()
    
    return out_img_array, out_origin 

