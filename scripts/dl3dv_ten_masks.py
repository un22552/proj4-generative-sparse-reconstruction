"""Reconstruct N067 native T-alpha masks and camera-only HF regions."""
from dl3dv_ten_restore import B,OLD,A,R,T,S,read,write,sha
from dl3dv_middle_bottleneck import train,regions,arr,cv2,torch
from evaluate_part12 import projection
from diff_gaussian_rasterization import _C
import numpy as np,subprocess,ctypes

def kernel():
    src=(OLD/'n055_attribution.cu').read_text()
    cu='#include <cuda_runtime.h>\n'+src[src.index('__global__'):src.index('std::vector<torch::Tensor> attribute_cuda')]+"""
extern "C" int invoke(const float2* xy,const float4* con,const float* rgb,const float* z,
 const int* ids,const int2* ranges,const float* T,float* peak,float* inner,float* med,
 float* alpha,float* out,int W,int H,cudaStream_t st) {
 attr_kernel<<<dim3((W+15)/16,(H+15)/16),dim3(16,16),0,st>>>(xy,con,rgb,z,ids,ranges,T,peak,inner,med,alpha,out,W,H);
 return (int)cudaGetLastError();
}"""
    (B/'peak.cu').write_text(cu)
    subprocess.run(['/usr/local/cuda/bin/nvcc','-arch=sm_86','-O3','--shared','-Xcompiler','-fPIC',str(B/'peak.cu'),'-o',str(B/'peak.so')],check=True)
    f=ctypes.CDLL(str(B/'peak.so')).invoke
    def compute(xy,con,rgb,z,ids,ranges,T,W,H):
        peak=torch.zeros_like(z);inner=peak.clone()
        med=torch.zeros((H,W),device='cuda');alpha=med.clone();out=torch.zeros((3,H,W),device='cuda')
        args=[xy,con,rgb,z,ids,ranges,T,peak,inner,med,alpha,out]
        assert all(x.is_cuda and x.is_contiguous() for x in args)
        assert f(*[ctypes.c_void_p(x.data_ptr()) for x in args],W,H,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))==0
        return peak,inner,med,alpha,out
    return compute

@torch.no_grad()
def main():
    train.setup_gpu()
    cv2.setNumThreads(1)
    compute=kernel()
    p=read(OLD/'protocol.json')
    src=p['source']
    renderer=train.create_model(S)
    assert train.model_hash(renderer.model)==read(T/S/'fixed6000.json')['initial_hashes']
    r=renderer;m=r.model
    xyz=m.get_xyz.detach();sc=m.get_scaling.detach();op=m.get_opacity.detach();rot=m.get_rotation.detach();features=m.get_features.detach()
    N=len(xyz);empty=torch.empty(0,device='cuda');bg=torch.zeros(3,device='cuda');assert N==src['model']['points']
    def raw(pose,K,W,H,colors=empty,sh=features):
     view=torch.as_tensor(np.linalg.inv(pose),device='cuda',dtype=torch.float32).T.contiguous();proj=projection(K,W,H,torch)
     return _C.rasterize_gaussians(bg,xyz,colors,op,sc,rot,1.,empty,view,view@proj,
      W/(2*float(K[0,0])),H/(2*float(K[1,1])),H,W,sh,p['active_sh'] if sh.numel() else 0,
      torch.as_tensor(pose[:3,3],device='cuda',dtype=torch.float32),False,False,False)
    def fields(out,W,H):
     rendered,color,radii,geom,binning,img,invdepth=out
     def parser(buf):
      off=0
      def take(count,dtype,size,shape=None):
       nonlocal off
       off=(off+127)//128*128;v=buf[off:off+count*size].view(dtype);off+=count*size
       return v.reshape(shape) if shape else v
      return take
     g=parser(geom);z=g(N,torch.float32,4);g(3*N,torch.uint8,1);g(N,torch.int32,4)
     xy=g(2*N,torch.float32,4,(N,2));g(6*N,torch.float32,4);con=g(4*N,torch.float32,4,(N,4));rgb=g(3*N,torch.float32,4,(N,3))
     ids=parser(binning)(rendered,torch.int32,4)
     im=parser(img);T=im(W*H,torch.float32,4);im(W*H,torch.int32,4);ranges=im(2*W*H,torch.int32,4,(W*H,2))
     peak,inner,med,alpha,recon=compute(xy,con,rgb,z,ids,ranges,T,W,H)
     diff=float((recon-color).abs().max());adiff=float((alpha-(1-T.reshape(H,W))).abs().max())
     assert diff<3e-5 and adiff<3e-5,(diff,adiff)
     return peak,dict(rgb_max=diff,alpha_max=adiff)
    fn=renderer.render_fn
    colors=torch.ones_like(renderer.model.get_xyz)
    def view(p,k,i):
        native=arr(renderer.render(p,k,256,256))
        store={}
        def override(*a,**kw):
            out=fn(*a,**kw,override_color=colors)
            store['inv']=out['depth'][0].cpu().numpy()
            return out
        renderer.render_fn=override
        try:
            alpha=arr(renderer.render(p,k,256,256))[:,:,0].copy()
        finally:
            renderer.render_fn=fn
        z=alpha/np.maximum(store['inv'],1e-8)
        assert np.isfinite(z).all() and (alpha>.85).mean()>.2
        return dict(id=i,pose=p,k=k,native=native,alpha=alpha,z=z)

    counts=read(OLD/'active_union.json')
    active=[];rois=[];details={}
    for i,seg in enumerate(p['segments']):
        sid=seg['id']
        tr=np.load(B/'pool'/str(i)/'trajectory.npz')
        poses,ks=tr['poses'],tr['K']
        vs=[view(pose,k,j) for j,(pose,k) in enumerate(zip(poses,ks))]
        rois.append([regions(v,[vs[0],vs[-1]])['hard'] for v in vs])
        peaks=[]
        for j in range(1,48):
            peak,gate=fields(raw(poses[j],ks[j],256,256),256,256)
            peaks.append(peak.cpu().numpy())
        act=np.max(peaks,axis=0)>p['active_rule']['threshold']
        details[sid]=int(act.sum())
        print(sid,details[sid],counts['counts'][sid],flush=True)
        assert details[sid]==counts['counts'][sid]
        if not sid.startswith('interval'):
            assert np.array_equal(act,np.load(A/'active'/(sid+'.npz'))['active'])
        active.append(act)
    union=np.any(active,axis=0)
    rois=np.array(rois)
    assert union.sum()==counts['union'] and rois[5,24].sum()==4340 and rois[:,1:48].sum((2,3)).min()>0
    np.savez_compressed(B/'masks.npz',active=union,hard=rois)
    write(B/'masks.json',dict(counts=details,active=int(union.sum()),sha=sha(B/'masks.npz')))
if __name__=='__main__':main()
