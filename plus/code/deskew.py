import cv2,numpy as np
def estimate(gray):
    ratio=min(1.,2200/max(gray.shape))
    if ratio<1:gray=cv2.resize(gray,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
    edge=cv2.Canny(gray,45,145)
    limit=max(gray.shape)
    cv2.setRNGSeed(0)
    lines=cv2.HoughLinesP(edge,1,np.pi/1800,threshold=max(20,round(.028*limit)),minLineLength=max(24,round(.049*limit)),maxLineGap=4)
    if lines is None:return 0.
    xs,ys,Xs,Ys=lines.reshape(-1,4).T
    alpha=(np.degrees(np.arctan2(Ys-ys,Xs-xs))+45.)%90-45.
    weights=np.hypot(Xs-xs,Ys-ys)
    ids=np.flatnonzero(abs(alpha)<5.)
    if len(ids)<4 or weights[ids].sum()<.55*weights.sum():return 0.
    ids=ids[np.argsort(alpha[ids])]
    j=np.searchsorted(np.cumsum(weights[ids]),weights[ids].sum()/2)
    result=float(alpha[ids[min(j,len(ids)-1)]])
    return result if abs(result)>.14 else 0.
