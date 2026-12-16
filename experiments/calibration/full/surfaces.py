"""Calibrated overhead RGB-D fixture. XY in metres, row axis points south."""
import numpy as np
from scipy.ndimage import binary_fill_holes, binary_dilation, label, find_objects

PITCH=.005
HEIGHT=2.4

def pixels(xy,shape):
    r,c=shape
    i=np.floor(r/2-xy[:,1]/PITCH).astype(int)
    j=np.floor(c/2+xy[:,0]/PITCH).astype(int)
    return i,j,(i>=0)&(i<r)&(j>=0)&(j<c)

def footprint(mask):
    # Only for replacing the old visual layer. Never used to infer support.
    return binary_dilation(binary_fill_holes(mask),iterations=3)

def obstacles(z,h,mask,removed_xy):
    labels,_=label(z<HEIGHT-h-.015)
    r,c=z.shape
    region=footprint(mask)
    i,j,ok=pixels(removed_xy,z.shape)
    excluded=set(labels[i[ok],j[ok]])
    boxes=[]
    for number,(sy,sx) in enumerate(find_objects(labels),1):
        inside=labels[sy,sx]==number
        if number in excluded or not (inside & region[sy,sx]).any():continue
        x=(sx.start+sx.stop-c)*PITCH/2
        y=(r-sy.start-sy.stop)*PITCH/2
        half=float(HEIGHT-z[sy,sx][inside].min()-h)/2
        boxes.append([x,y,h+half,(sx.stop-sx.start)*PITCH/2,(sy.stop-sy.start)*PITCH/2,half])
    return boxes
