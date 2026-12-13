import os
import numpy as np
from PIL import Image
rng=np.random.default_rng(41)
def median_filter(img,k):
    p=k//2; a=np.pad(img,p,mode="edge"); out=np.empty_like(img)
    for r in range(img.shape[0]):
        for c in range(img.shape[1]): out[r,c]=np.median(a[r:r+k,c:c+k])
    return out
def psnr(a,b):
    mse=np.mean((a-b)**2)
    return 99. if mse==0 else 10*np.log10(255**2/mse)
if os.path.exists("input_image.png"):
    clean=np.asarray(Image.open("input_image.png").convert("L"),float)
else:
    clean=np.zeros((96,96)); clean[20:76,20:76]=180; clean[35:61,35:61]=255
noisy=clean.copy(); mask=rng.random(clean.shape)
noisy[mask<.04]=0; noisy[(mask>=.04)&(mask<.08)]=255
# Cellular population: each cell holds a filter-window gene (3, 5, or 7).
windows=[3,5,7]; pop=rng.integers(0,3,12)
def fit(g): return psnr(clean,median_filter(noisy,windows[int(g)]))
for _ in range(30):
    nxt=pop.copy()
    for i in range(len(pop)):
        hood=[(i-1)%len(pop),i,(i+1)%len(pop)]
        parent=max(hood,key=lambda j:fit(pop[j])); child=pop[parent]
        if rng.random()<.25: child=int(rng.integers(3))
        if fit(child)>=fit(pop[i]): nxt[i]=child
    pop=nxt
gene=max(pop,key=fit); restored=median_filter(noisy,windows[int(gene)])
Image.fromarray(noisy.astype("uint8")).save("noisy_image.png")
Image.fromarray(restored.astype("uint8")).save("denoised_image.png")
print("Selected filter window:",windows[int(gene)])
print("PSNR before:",round(psnr(clean,noisy),3),"dB")
print("PSNR after:",round(psnr(clean,restored),3),"dB")
print("Saved noisy_image.png and denoised_image.png")
