import numpy as np

def circ_hough(in_img_array:np.ndarray,
                R_max: float, dim:np.ndarray, V_min: int): 
    
    bins_x, bins_y, bins_r = dim
    height, width = in_img_array.shape

    dx = width / bins_x      # how much space each bin gets
    dy = height / bins_y
    dr = R_max / bins_r
 
    H = np.zeros((bins_y, bins_x, bins_r), dtype=int)    #Hough Matrix

    edge_points = np.argwhere(in_img_array == 1)   #points where edge was detected 

    for a_bin in range(bins_x):
        a = (a_bin + 0.5) * dx
        for b_bin in range(bins_y):              #similar procedure to Hough-line algorithm but for circles this time 
            b = (b_bin + 0.5) * dy

            for (y, x) in edge_points:
                dist = np.sqrt((x - a)**2 + (y - b)**2)    #calculate distance from possible center
                r_bin = int(dist / dr)                     #and find in which bin it belongs 

                if 0 <= r_bin < bins_r:
                    H[b_bin, a_bin, r_bin] += 1             #add a vote

    centers = []
    radii = []

    for b_bin in range(bins_y):
        for a_bin in range(bins_x):
            for r_bin in range(bins_r):
                if H[b_bin, a_bin, r_bin] >= V_min:     #if Votes>=Vmin then its valid circle
                    a = (a_bin + 0.5) * dx
                    b = (b_bin + 0.5) * dy
                    r = (r_bin + 0.5) * dr
                    centers.append([a, b])     #add center and r in the arrays
                    radii.append(r)

    return np.array(centers), np.array(radii)
