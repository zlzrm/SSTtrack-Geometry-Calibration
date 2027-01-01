"""First-frame signed spectral boundary contrasts with gray and magnitude controls."""

import cv2
import numpy as np

from .images import cube_region


MODES = ("spectral", "gray", "magnitude")

OFFSETS = np.linspace(-.12, .12, 9, dtype=np.float32)

SITES = np.linspace(.12, .88, 9, dtype=np.float32)

NORMAL = np.array([[-1,0],[1,0],[0,-1],[0,1]],dtype=np.float32)

SAMPLE = np.array([-.04,-.08,.04,.08],dtype=np.float32)

def signed_profile(frame, box):
    """Widths and heights are in half-open image edges; sample pixel centers."""
    x,y,w,h = box
    bounds = np.array(frame[0].shape[::-1]) // 4
    sizes = np.maximum(12., [w,w,h,h]).astype(np.float32)
    pts = np.zeros((4,9,2),np.float32)
    pts[0,:,0],pts[1,:,0] = x,x+w
    pts[:2,:,1] = y+h*SITES
    pts[2,:,1],pts[3,:,1] = y,y+h
    pts[2:,:,0] = x+w*SITES
    shifts = (OFFSETS[:,None] + SAMPLE[None,:])[None,:,:,None] * (sizes[:,None]*NORMAL)[:,None,None,:]
    xy = pts[:,:,None,None,:] + shifts[:,None,:,:,:] - .5
    valid = ((xy >= 0) & (xy <= bounds-1)).all(axis=(-1,-2))
    start = np.clip(np.floor(xy.min(axis=(0,1,2,3))).astype(int),0,bounds-1)
    end = np.clip(np.ceil(xy.max(axis=(0,1,2,3))).astype(int)+1,start+1,bounds)
    cube = cube_region(frame,start,end)
    uv = (xy.reshape(36,36,2) - start).astype(np.float32)
    values = cv2.remap(cube,uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    values = values.reshape(4,9,9,4,16).astype(np.float32)
    return .5*(values[:,:,:,0]+values[:,:,:,1]-values[:,:,:,2]-values[:,:,:,3]),valid

def rms(v):
    return np.sqrt(np.mean(v*v,axis=-1))

class BoundaryProfile:
    def __init__(self, frame, box):
        first, valid = signed_profile(frame,box)
        self.reference = first[:,:,4].copy()
        self.valid = valid[:,:,4].copy()
        self.norm = rms(self.reference)
        self.average = self.reference.mean(axis=-1)
        self.initial = self.peaks(first,valid)

    def peaks(self,current,valid):
        norm = rms(current)
        dot = np.einsum('stc,stoc->sto',self.reference,current)/16
        projection = dot / np.maximum(self.norm[:,:,None],1e-6)
        signed = projection * np.clip(projection/np.maximum(norm,1e-6),0.,1.)
        gray = np.maximum(0.,current.mean(axis=-1)*np.sign(self.average)[:,:,None])
        scores = np.stack([signed,gray,norm])
        ref = np.stack([self.norm,abs(self.average),self.norm])
        # Require the entire search profile to be visible, avoiding padding artifacts.
        visible = valid.all(axis=-1) & self.valid
        peak = scores.max(axis=-1)
        # When several nearby candidates tie exactly, use the closest to zero.
        order = np.argsort(abs(OFFSETS),kind='stable')
        indices = order[np.argmax(scores[...,order],axis=-1)]
        good = visible & (ref>=4.) & (peak>=np.maximum(3.,.25*ref))
        good &= peak - np.median(scores,axis=-1)>=1.
        return OFFSETS[indices],good

    def size_change(self, frame, box):
        candidate, good = self.peaks(*signed_profile(frame,box))
        initial, first_good = self.initial
        residual = candidate-initial
        good &= first_good
        # Median per side with exact arithmetic for odd/even accepted counts.
        count = good.sum(axis=-1)
        low = np.maximum(count-1,0)//2
        high = count//2
        def median(values):
            ordered = np.sort(np.where(good,values,1.e6),axis=-1)
            a = np.take_along_axis(ordered,low[...,None],axis=-1)[...,0]
            b = np.take_along_axis(ordered,high[...,None],axis=-1)[...,0]
            return .5*(a+b)
        shift = median(residual)
        spread = median(abs(residual-shift[:,:,None]))
        accept = (count>=4)&(spread<=.060001)
        paired = accept.reshape(3,2,2).all(axis=-1)
        pixels = shift.reshape(3,2,2).sum(axis=-1) * np.maximum(12.,box[2:])
        return np.where(paired,np.clip(pixels,-.15*box[2:],.15*box[2:]),0.), paired


def adjust(base,delta,alpha,bounds):
    if alpha==0:
        return base.copy()
    center=base[:,:2]+.5*base[:,2:]
    cap=2*np.minimum(center,bounds-center)
    size=np.clip(base[:,2:]+alpha*delta,1.,np.maximum(1.,cap))
    active=(delta!=0)&(cap>=1.)
    box=np.column_stack([np.where(active,center-.5*size,base[:,:2]),np.where(active,size,base[:,2:])])
    np.testing.assert_allclose(box[:,:2]+box[:,2:]/2,center,atol=1.e-9,rtol=0)
    return box
