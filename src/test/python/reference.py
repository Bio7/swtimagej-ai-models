"""Reference data for CompareWithPython: small models and the results of onnxruntime, numpy and stardist.
Arguments: the output folder, the StarDist model 2d_versatile_fluo.onnx, two images of nuclei (TIFF, PNG).
Needs: onnx onnxruntime numpy scipy tifffile imageio stardist"""
import numpy as np, onnx, json, os, sys, onnxruntime as ort
from onnx import helper as H, TensorProto as T, numpy_helper as N
import tifffile
from stardist.nms import non_maximum_suppression as nms
from stardist.geometry import polygons_to_label
out=sys.argv[1]; r=np.random.default_rng(7); man=[]
def sess(p): return ort.InferenceSession(p,providers=['CPUExecutionProvider'])
def save(n,nodes,inp,outp,init,intype=T.FLOAT,outtype=T.FLOAT):
    g=H.make_graph(nodes,'g',[H.make_tensor_value_info('in',intype,inp)],[H.make_tensor_value_info(o,outtype,s) for o,s in outp],init)
    m=H.make_model(g,opset_imports=[H.make_opsetid('',17)]); m.ir_version=8; onnx.checker.check_model(m); onnx.save(m,f'{out}/{n}.onnx')
def W(name,*s): return N.from_array(r.normal(0,1,s).astype('f4'),name)
def refl(a,H_,W_): return np.pad(a,[(0,0)]*(a.ndim-2)+[(0,H_-a.shape[-2]),(0,W_-a.shape[-1])],mode='reflect')
def bil(a,h,w,fy,fx): # a: c,oh,ow
    oh,ow=a.shape[1:]; y=np.clip((np.arange(h)+.5)*fy-.5,0,oh-1); x=np.clip((np.arange(w)+.5)*fx-.5,0,ow-1); iy=y.astype(int); ix=x.astype(int); jy=np.minimum(iy+1,oh-1); jx=np.minimum(ix+1,ow-1); ay=(y-iy)[:,None]; ax=x-ix
    return (a[:,iy][:,:,ix]*(1-ax)+a[:,iy][:,:,jx]*ax)*(1-ay)+(a[:,jy][:,:,ix]*(1-ax)+a[:,jy][:,:,jx]*ax)*ay
def case(n,src,kind,exp):
    src=np.asarray(src,'f4'); src.tofile(f'{out}/{n}.src'); np.asarray(exp).astype('f4').tofile(f'{out}/{n}.exp'); man.append(f'{n}\t{src.shape[2]}\t{src.shape[1]}\t{src.shape[0]}\t{kind}')
def spec(n,**k): json.dump(k,open(f'{out}/{n}.json','w'),indent=1)
def smooth(c,h,w): 
    from scipy.ndimage import gaussian_filter as g
    a=np.stack([g(r.normal(0,1,(h,w)),5) for _ in range(c)]); return (a-a.min())/(a.max()-a.min())*255
# 1: land cover: RGB, ImageNet scaling, logits at 1/4, 5 classes, NCHW, whole image
def seg(n,fixed=None):
    d=fixed or ('h','w')
    save(n,[H.make_node('Conv',['in','a','ab'],['h1'],kernel_shape=[4,4],strides=[4,4]),H.make_node('Tanh',['h1'],['h2']),H.make_node('Conv',['h2','b','bb'],['out'],kernel_shape=[3,3],pads=[1,1,1,1])],[1,3,*d],[('out',[1,5,*( [fixed[0]//4,fixed[1]//4] if fixed else ['oh','ow'])])],[W('a',8,3,4,4),W('ab',8),W('b',5,8,3,3),W('bb',5)])
mean=[.485,.456,.406]; std=[.229,.224,.225]
cls=[{'name':n,'color':c} for n,c in (('soil','#8c564b'),('grass','#2ca02c'),('shrub','#bcbd22'),('tree','#006400'),('water','#1f77b4'))]
pre=[{'id':'scale_linear','gain':1/255},{'id':'fixed_zero_mean_unit_variance','mean':mean,'std':std}]
def prep(a): return ((a/255-np.array(mean)[:,None,None])/np.array(std)[:,None,None]).astype('f4')
def soft(a): e=np.exp(a-a.max(0)); return e/e.sum(0)
seg('land'); spec('land',name='Land cover test',model='land.onnx',input={'axes':'bcyx','preprocessing':pre},output={'type':'classes','activation':'softmax','classes':cls},tiles={'size':2048,'multiple':4,'overlap':32})
a=smooth(3,333,450); p=refl(prep(a),336,452); y=sess(f'{out}/land.onnx').run(None,{'in':p[None]})[0][0]; u=bil(y,333,450,.25,.25); case('land',a,'classes',np.concatenate([u.argmax(0).ravel(),soft(u).max(0).ravel()]))
# 2: tiled = whole (small receptive field; a size that needs no padding)
spec('landtiles',model='land.onnx',input={'axes':'bcyx','preprocessing':pre},output={'type':'classes','activation':'softmax','classes':cls},tiles={'size':128,'multiple':4,'overlap':16})
a=smooth(3,600,812); y=sess(f'{out}/land.onnx').run(None,{'in':prep(a)[None]})[0][0]; u=bil(y,600,812,.25,.25); case('landtiles',a,'classes',np.concatenate([u.argmax(0).ravel(),soft(u).max(0).ravel()]))
# 3: fixed size 64x96
seg('fixed',(64,96)); m=onnx.load(f'{out}/fixed.onnx'); d=onnx.load(f'{out}/land.onnx'); del m.graph.initializer[:]; m.graph.initializer.extend(d.graph.initializer); onnx.save(m,f'{out}/fixed.onnx')
spec('fixed',model='fixed.onnx',input={'preprocessing':pre},output={'type':'classes','activation':'softmax'},tiles={'multiple':4,'overlap':16}); case('fixed',a,'classes',np.concatenate([u.argmax(0).ravel(),soft(u).max(0).ravel()]))
# 4: class numbers (argmax inside, int64, no channel axis), uint8 NHWC input
save('argmax',[H.make_node('Cast',['in'],['f'],to=T.FLOAT),H.make_node('Transpose',['f'],['t'],perm=[0,3,1,2]),H.make_node('Conv',['t','a','ab'],['h'],kernel_shape=[3,3],pads=[1,1,1,1]),H.make_node('ArgMax',['h'],['out'],axis=1,keepdims=0)],['b','h','w',3],[('out',['b','h','w'])],[W('a',4,3,3,3),W('ab',4)],T.UINT8,T.INT64)
a=np.round(smooth(3,77,91)); y=sess(f'{out}/argmax.onnx').run(None,{'in':a.transpose(1,2,0)[None].astype('u1')})[0][0]; case('argmax',a,'classes',np.concatenate([y.ravel(),np.ones(y.size)])) # no description: guessed
# 5: probability map, percentiles + zero mean, sigmoid, channel-less batch-less [y,x]?  2 channels input
save('prob',[H.make_node('Conv',['in','a','ab'],['out'],kernel_shape=[3,3],pads=[1,1,1,1])],['b',2,'h','w'],[('out',['b',1,'h','w'])],[W('a',1,2,3,3),W('ab',1)])
spec('prob',model='prob.onnx',input={'axes':'bcyx','preprocessing':[{'id':'scale_range','axes':['y','x'],'min_percentile':1,'max_percentile':99.8},{'id':'clip','min':0,'max':1},{'id':'zero_mean_unit_variance','axes':['y','x']}]},output={'type':'probability','activation':'sigmoid','threshold':.6,'min_size':20})
a=smooth(2,200,300)*37; q=[]
for c in a.astype('f4'):
    lo,hi=np.percentile(c,[1,99.8]); c=np.clip((c-lo)/(hi-lo+1e-6),0,1); q.append((c-c.mean())/(c.std()+1e-6))
y=sess(f'{out}/prob.onnx').run(None,{'in':np.array(q,'f4')[None]})[0][0,0]; y=1/(1+np.exp(-y)); case('prob',a,'map',y)
from scipy.ndimage import label
l,n=label(y>.6,np.ones((3,3))); s=np.bincount(l.ravel())[1:]; man[-1]+=f'\t{(s>=20).sum()}\t{s[s>=20].sum()}'
# 6: a signal: bcx, 3 classes (baseline, pulse, shoulder), tiled
save('signal',[H.make_node('Conv',['in','a','ab'],['h'],kernel_shape=[9],pads=[4,4]),H.make_node('Tanh',['h'],['h2']),H.make_node('Conv',['h2','b','bb'],['out'],kernel_shape=[9],pads=[4,4])],['b',1,'x'],[('out',['b',3,'x'])],[W('a',6,1,9),W('ab',6),W('b',3,6,9),W('bb',3)])
x=np.arange(5000.); s=sum(h*np.exp(-(x-c)**2/2/w**2) for h,c,w in ((900,400,12),(300,470,15),(1500,1800,25),(700,3100,40),(100,4400,10)))+r.normal(0,3,5000)+50
for n,t in (('signal',8192),('signaltiles',512)):
    spec(n,model='signal.onnx',input={'axes':'bcx','preprocessing':[{'id':'scale_range','min_percentile':0,'max_percentile':100}]},output={'type':'classes','activation':'softmax','classes':['background','pulse','shoulder']},tiles={'size':t,'overlap':16})
    f=s.astype('f4'); f=(f-f.min())/(f.max()-f.min()+1e-6); y=sess(f'{out}/signal.onnx').run(None,{'in':f[None,None].astype('f4')})[0][0]; case(n,s[None,None],'classes',np.concatenate([y.argmax(0),soft(y).max(0)]))
# 6b: pulses of a signal, a model made by hand: smoothed signal above the local baseline
g=np.exp(-np.arange(-16,17)**2/2/4.**2); g/=g.sum(); box=np.ones(801)/801; k=-box.copy(); k[400-16:400+17]+=g
save('pulses',[H.make_node('Pad',['in','pads'],['q'],mode='edge'),H.make_node('Conv',['q','k','kb'],['out'],kernel_shape=[801])],['b',1,'x'],[('out',['b',2,'x'])],[N.from_array(np.array([0,0,400,0,0,400],'i8'),'pads'),N.from_array(np.stack([0*k,k*400])[:,None].astype('f4'),'k'),N.from_array(np.array([0,-12],'f4'),'kb')])
spec('pulses',name='Pulse finder (test)',model='pulses.onnx',input={'axes':'bcx','preprocessing':[{'id':'scale_range','min_percentile':0,'max_percentile':100}]},output={'type':'classes','activation':'softmax','min_size':5,'classes':['background',{'name':'pulse','color':'#d62728'}]},tiles={'size':65536})
f=s.astype('f4'); f=(f-f.min())/(f.max()-f.min()+1e-6); y=sess(f'{out}/pulses.onnx').run(None,{'in':f[None,None].astype('f4')})[0][0]; case('pulses',s[None,None],'classes',np.concatenate([y.argmax(0),soft(y).max(0)]))
# 7: half precision input and output
save('half',[H.make_node('Mul',['in','k'],['out'])],['b','c','h','w'],[('out',['b','c','h','w'])],[N.from_array(np.array(2,'f2'),'k')],T.FLOAT16,T.FLOAT16)
spec('half',model='half.onnx',input={'axes':'bcyx','channels':3},output={'type':'map'}); a=np.round(smooth(3,50,60)); case('half',a,'map',a*2)
# 8 StarDist
def star(n,img,**k):
    img=img.astype('f4'); lo,hi=np.percentile(img,[1,99.8]); x=(img-lo)/(hi-lo+1e-6); h,w=x.shape; p=refl(x,max(208,-(-h//16)*16),max(208,-(-w//16)*16)).astype('f4')
    y=ort.InferenceSession(sys.argv[2],providers=['CPUExecutionProvider']).run(None,{'input':p[None,...,None]})[0][0,:h,:w]
    pt,pr,d=nms(y[...,1:],y[...,0],grid=(1,1),prob_thresh=0.479071463157368,nms_thresh=0.3,b=2); lab=polygons_to_label(d,pt,prob=pr,shape=(h,w)); case(n,img[None],'stardist',lab); man[-1]+=f'\t{len(pt)}'; print(n,img.shape,len(pt))
i2=tifffile.imread(sys.argv[3]); print(i2.shape,i2.dtype); star('nuclei',i2)
big=np.tile(i2,(3,3))[:1500,:1500]; star('nucleibig',big)
from imageio.v2 import imread
star('sample',imread(sys.argv[4]))
open(f'{out}/manifest.txt','w').write('\n'.join(man)+'\n')
