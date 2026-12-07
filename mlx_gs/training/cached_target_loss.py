"""Opt-in separable DSSIM that reuses immutable target moments."""
from collections import OrderedDict

import mlx.core as mx

from mlx_gs.training.losses import gaussian_kernel


class TargetLossCache:
    """Keep only bounded target-side tensors. The image remains differentiable."""

    def __init__(self,max_bytes=48*2**20):
        if type(max_bytes) is not int or max_bytes<1:
            raise ValueError("Invalid target statistics budget")
        self.max_bytes=max_bytes
        self.bytes=0
        self.moments=OrderedDict()
        window=gaussian_kernel(11,1.5)
        self.horizontal=mx.tile(window[None,None,:,None],(3,1,1,1))
        self.vertical=mx.tile(window[None,:,None,None],(3,1,1,1))

    def _filter(self,values):
        values=mx.conv2d(values,self.horizontal,padding=(0,5),groups=3)
        return mx.conv2d(values,self.vertical,padding=(5,0),groups=3)

    def prepare(self,target):
        if target.ndim!=3 or target.shape[-1]!=3 or target.dtype!=mx.float32:
            raise ValueError("Expected a float32 HWC RGB target")
        key=id(target)
        if key not in self.moments:
            size=3*target.nbytes
            if size>self.max_bytes:
                raise MemoryError("One target exceeds the statistics budget")
            while self.bytes+size>self.max_bytes:
                self.bytes-=self.moments.popitem(last=False)[1][3]
            mean,second=self._filter(mx.stack([target,mx.square(target)]))
            mx.eval(mean,second)
            self.moments[key]=(target,mean,second,size)
            self.bytes+=size
        self.moments.move_to_end(key)
        return self.moments[key][1:3]

    def __call__(self,image,target):
        if image.shape!=target.shape or image.dtype!=mx.float32:
            raise ValueError("Expected matched float32 image and target")
        target_mean,target_second=self.prepare(target)
        mean,second,cross=self._filter(mx.stack([image,mx.square(image),image*target]))
        m1,m2,product=mx.square(mean),mx.square(target_mean),mean*target_mean
        numerator=(2*product+.01**2)*(2*(cross-product)+.03**2)
        denominator=(m1+m2+.01**2)*(second-m1+target_second-m2+.03**2)
        return .8*mx.mean(mx.abs(image-target))+.2*(1-mx.mean(numerator/denominator))
