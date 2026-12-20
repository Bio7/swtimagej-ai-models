"""Reference data for CompareYolo: a detector of bright red and green discs, made by hand, in the layouts of YOLO,
YOLOX and RT-DETR, and the results of onnxruntime and numpy. Argument: the output folder. Needs: onnx onnxruntime numpy tifffile"""
import sys, os, json, numpy as np, onnx, onnxruntime as ort, tifffile
from onnx import helper as H, TensorProto as T, numpy_helper as N
out=sys.argv[1]; r=np.random.default_rng(11)
K,ST=40,8  # window and distance of the cells
def model(name,S,layout,seg,meta,half=False):
    g=S//ST; c=np.arange(K)-(K-1)/2; X,Y=np.meshgrid(c,c); one=np.ones((K,K)); z=0*one
    k=np.stack([np.stack([one if i==ch else z for i in range(3)]) for ch in (0,1)]+[np.stack([X,X,z]),np.stack([Y,Y,z])]).astype('f4')
    p=(K-ST)//2; gx,gy=np.meshgrid((np.arange(g)+.5)*ST,(np.arange(g)+.5)*ST); cen=np.stack([gx.ravel(),gy.ravel()])[None].astype('f4')
    I=lambda n,a:N.from_array(np.array(a),n)
    init=[I('k',k),I('cen',cen),I('one',np.float32(.01)),I('pi',np.float32(1/np.pi/(240/255-.5))),I('two',np.float32(2.)),I('gain',np.float32(.08)),I('s1',np.array([1,4,-1],'i8')),I('dark',np.float32(.5)),I('ax1',np.array([1],'i8')),I('sp',np.array([2,2],'i8'))]
    n=[H.make_node('Sub',['images','dark'],['i1']),H.make_node('Relu',['i1'],['i2']),
       H.make_node('Conv',['i2','k'],['c'],kernel_shape=[K,K],strides=[ST,ST],pads=[p]*4),H.make_node('Reshape',['c','s1'],['f']),H.make_node('Split',['f','sp'],['m','xy'],axis=1),
       H.make_node('ReduceSum',['m','ax1'],['m0'],keepdims=1),H.make_node('Add',['m0','one'],['m1']),H.make_node('Div',['xy','m1'],['d']),H.make_node('Add',['cen','d'],['xyc']),
       H.make_node('Mul',['m0','pi'],['a']),H.make_node('Sqrt',['a'],['rad']),H.make_node('Mul',['rad','two'],['dia']),H.make_node('Concat',['dia','dia'],['wh'],axis=1),
       # score: the mass, less for cells away from the centre
       H.make_node('Mul',['d','d'],['dd']),H.make_node('ReduceSum',['dd','ax1'],['dist'],keepdims=1),H.make_node('Mul',['m','gain'],['sg0']),H.make_node('Min',['sg0','ten'],['sg']),H.make_node('Sub',['sg','dist0'],['lg']),H.make_node('Sigmoid',['lg'],['sc'])]
    n.insert(-2,H.make_node('Mul',['dist','k2'],['d2'])); n.insert(-2,H.make_node('Add',['d2','five'],['dist0'])); init+= [I('ten',np.float32(10.)),I('k2',np.float32(.1)),I('five',np.float32(5.))]
    NC,M=2,0; parts=['xyc','wh','sc']
    if seg:
        M=4; w=np.zeros((4,3,4,4),'f4'); w[0]=1/16.; w[1,0]=.01; w[2,1]=.01; init+=[I('pw',w),I('pb',np.array([-.45,0,0,0],'f4')),I('cw',np.array([[[10.],[.1],[.2],[.3]]],'f4')),I('tw',np.array([1,1,g*g],'i8'))]
        n+=[H.make_node('Conv',['images','pw','pb'],['protos'],kernel_shape=[4,4],strides=[4,4]),H.make_node('Tile',['cw','tw'],['co'])]; parts.append('co')
    if layout=='v8': n.append(H.make_node('Concat',parts,['out'],axis=1)); sh=[1,4+NC+M,g*g]
    if layout=='v5':
        init.append(I('ones',np.full((1,1,g*g),.9,'f4'))); parts.insert(2,'ones'); n+=[H.make_node('Concat',parts,['q'],axis=1),H.make_node('Transpose',['q'],['out'],perm=[0,2,1])]; sh=[1,g*g,5+NC+M]
    if layout=='nms': # the best 60 as corners, score, class
        init+=[I('h',np.float32(.5)),I('n60',np.array([60],'i8'))]
        n+=[H.make_node('Mul',['wh','h'],['wh2']),H.make_node('Sub',['xyc','wh2'],['p0']),H.make_node('Add',['xyc','wh2'],['p1']),H.make_node('ReduceMax',['sc'],['best'],axes=[1],keepdims=1),H.make_node('ArgMax',['sc'],['ci'],axis=1,keepdims=1),H.make_node('Cast',['ci'],['cf'],to=T.FLOAT),
            H.make_node('Concat',['p0','p1','best','cf']+(['co'] if seg else []),['q'],axis=1),H.make_node('Transpose',['q'],['q2'],perm=[0,2,1]),H.make_node('ReduceMax',['sc'],['b1'],axes=[1],keepdims=0),H.make_node('TopK',['b1','n60'],['tv','ti'],axis=1),H.make_node('Squeeze',['ti','z0'],['ti1']),H.make_node('Gather',['q2','ti1'],['out'],axis=1)]
        init.append(I('z0',np.array([0],'i8'))); sh=[1,60,6+M]
    ins=[H.make_tensor_value_info('images',T.FLOAT,[1,3,S,S])]; outs=None
    if layout.startswith('yolox'): # blue, green, red, 0 - 255; relative to the cells, the sizes as logarithms
        n[0]=H.make_node('Sub',['rgb','dark'],['i1']); n[:0]=[H.make_node('Gather',['images','rev'],['g255'],axis=1),H.make_node('Div',['g255','c255'],['rgb'])]
        rest=(S//16)**2+(S//32)**2; init+=[I('rev',np.array([2,1,0],'i8')),I('c255',np.float32(255)),I('ones',np.full((1,1,g*g),.9,'f4')),I('eight',np.float32(8)),I('cell',((cen/8)-.5).astype('f4')),I('rest',np.zeros((1,7,rest),'f4')),I('tiny',np.float32(1))]
        raw=layout=='yolox'
        if raw: n+=[H.make_node('Div',['xyc','eight'],['x8']),H.make_node('Sub',['x8','cell'],['bx']),H.make_node('Max',['wh','tiny'],['whm']),H.make_node('Div',['whm','eight'],['w8']),H.make_node('Log',['w8'],['bw'])]
        n+=[H.make_node('Concat',(['bx','bw'] if raw else ['xyc','wh'])+['ones','sc'],['q'],axis=1),H.make_node('Concat',['q','rest'],['q3'],axis=2),H.make_node('Transpose',['q3'],['out'],perm=[0,2,1])]; sh=[1,g*g+rest,7]
    if layout in ('detr1','detrhf'): # 0 - 1; the scores, or the logits as another output
        init.append(I('S',np.float32(S))); n+=[H.make_node('Concat',['xyc','wh'],['q'],axis=1),H.make_node('Div',['q','S'],['q1'])]; sh=[1,g*g,6]
        if layout=='detr1': n+=[H.make_node('Concat',['q1','sc'],['q2'],axis=1),H.make_node('Transpose',['q2'],['out'],perm=[0,2,1])]
        else:
            n+=[H.make_node('Transpose',['q1'],['pred_boxes'],perm=[0,2,1]),H.make_node('Transpose',['lg'],['logits'],perm=[0,2,1])]
            outs=[H.make_tensor_value_info('logits',T.FLOAT,['batch_size','num_queries',2]),H.make_tensor_value_info('pred_boxes',T.FLOAT,['batch_size','num_queries',4])]
    if layout=='detr3': # corners in pixels of the size given as the second input, labels, scores
        init+=[I('h',np.float32(.5)),I('S',np.float32(S)),I('a1',np.array([1],'i8'))]; ins.insert(0,H.make_tensor_value_info('orig_target_sizes',T.INT64,['N',2]))
        n+=[H.make_node('Mul',['wh','h'],['wh2']),H.make_node('Sub',['xyc','wh2'],['p0']),H.make_node('Add',['xyc','wh2'],['p1']),H.make_node('Concat',['p0','p1'],['q'],axis=1),H.make_node('Transpose',['q'],['q1'],perm=[0,2,1]),H.make_node('Div',['q1','S'],['q2']),
            H.make_node('Cast',['orig_target_sizes'],['of'],to=T.FLOAT),H.make_node('Concat',['of','of'],['o4'],axis=1),H.make_node('Unsqueeze',['o4','a1'],['o5']),H.make_node('Mul',['q2','o5'],['boxes']),H.make_node('ReduceMax',['sc'],['scores'],axes=[1],keepdims=0),H.make_node('ArgMax',['sc'],['labels'],axis=1,keepdims=0)]
        outs=[H.make_tensor_value_info('labels',T.INT64,['N',g*g]),H.make_tensor_value_info('boxes',T.FLOAT,['N',g*g,4]),H.make_tensor_value_info('scores',T.FLOAT,['N',g*g])]
    outs=outs or [H.make_tensor_value_info('out',T.FLOAT,sh)]+([H.make_tensor_value_info('protos',T.FLOAT,[1,4,S//4,S//4])] if seg else [])
    m=H.make_model(H.make_graph(n,'yolo',ins,outs,init),opset_imports=[H.make_opsetid('',17)]); m.ir_version=8
    for a,b in meta.items(): e=m.metadata_props.add(); e.key=a; e.value=b
    onnx.checker.check_model(m); onnx.save(m,f'{out}/{name}.onnx')
def scene(w,h,n,rad=(9,15),seed=1):
    q=np.random.default_rng(seed); a=q.integers(8,24,(h,w,3)).astype(float); P=[]; Y,X=np.mgrid[:h,:w]
    for _ in range(100000):
        if len(P)==n: break
        R=q.uniform(*rad); x=q.uniform(R+2,w-R-2); y=q.uniform(R+2,h-R-2)
        if all(np.hypot(x-p[0],y-p[1])>R+p[2]+36 for p in P): P.append((x,y,R,int(q.integers(0,2))))
    for x,y,R,c in P:
        y0,y1,x0,x1=int(y-R-2),int(y+R+3),int(x-R-2),int(x+R+3); d=np.hypot(X[y0:y1,x0:x1]+.5-x,Y[y0:y1,x0:x1]+.5-y); s=a[y0:y1,x0:x1]; s[d<=R]=np.where(np.arange(3)==c,240,30)
    return a.round().astype('u1'),P
def bil(p,y,x): # p: h,w; y,x grids
    h,w=p.shape; y=np.clip(y,0,h-1); x=np.clip(x,0,w-1); iy=y.astype(int); ix=x.astype(int); jy=np.minimum(iy+1,h-1); jx=np.minimum(ix+1,w-1); ay=(y-iy)[:,None]; ax=x-ix
    return (p[iy][:,ix]*(1-ax)+p[iy][:,jx]*ax)*(1-ay)+(p[jy][:,ix]*(1-ax)+p[jy][:,jx]*ax)*ay
def detect(name,S,layout,seg,img,thr=.25,iou=.7):
    h,w=img.shape[:2]; R=min(S/h,S/w); nw,nh=round(w*R),round(h*R); px,py=round((S-nw)/2-.1),round((S-nh)/2-.1); a=np.full((3,S,S),114.)
    x='yolox' in layout; d='detr' in layout
    if x: nw,nh,px,py=int(w*R),int(h*R),0,0
    if d:
        from PIL import Image
        nw,nh,px,py=S,S,0,0; a=np.stack([np.asarray(Image.fromarray(img[...,c].astype('f4')).resize((S,S),Image.BILINEAR)) for c in range(3)])
    else:
     for c in range(3): a[c,py:py+nh,px:px+nw]=bil(img[...,c].astype(float),(np.arange(nh)+.5)*h/nh-.5,(np.arange(nw)+.5)*w/nw-.5)
    feed={'images':(a[None]/255).astype('f4')}
    if x: feed={'images':a[None,::-1].astype('f4')}
    if layout=='detr3': feed['orig_target_sizes']=np.array([[w,h]],'i8')
    o=ort.InferenceSession(f'{out}/{name}.onnx',providers=['CPUExecutionProvider']).run(None,feed); q=o[0][0].astype(float)
    if layout=='yolox': # demo_postprocess of YOLOX
        k=0
        for st in (8,16,32):
            for gy in range(S//st):
                for gx in range(S//st): q[k,:2]=(q[k,:2]+[gx,gy])*st; q[k,2:4]=np.exp(q[k,2:4])*st; k+=1
    if layout=='v8': q=q.T
    if layout=='detrhf': p=1/(1+np.exp(-q)); B4=o[1][0].astype(float)
    if layout=='detr1': p=q[:,4:]; B4=q[:,:4]
    if layout in ('detrhf','detr1'): b=np.c_[B4[:,:2]-B4[:,2:]/2,B4[:,:2]+B4[:,2:]/2]*S; s=p.max(1); c=p.argmax(1); co=None
    elif layout=='detr3': b=o[1][0].astype(float)*[S/w,S/h,S/w,S/h]; s=o[2][0]; c=o[0][0]; co=None
    elif layout=='nms': b=q[:,:4]; s=q[:,4]; c=q[:,5].astype(int); co=q[:,6:]
    else:
        f=5 if layout=='v5' or x else 4; b=np.c_[q[:,:2]-q[:,2:4]/2,q[:,:2]+q[:,2:4]/2]; s=q[:,f:f+2].max(1)*(q[:,4] if f==5 else 1); c=q[:,f:f+2].argmax(1); co=q[:,f+2:]
    i=np.flatnonzero(s>thr); i=i[np.argsort(-s[i],kind='stable')]; keep=[]
    for k in i:
        ok=True
        if layout!='nms' and not d:
            for j in keep:
                if c[j]!=c[k]: continue
                cw=min(b[j,2],b[k,2])-max(b[j,0],b[k,0]); ch=min(b[j,3],b[k,3])-max(b[j,1],b[k,1])
                if cw>0 and ch>0 and cw*ch/(np.prod(b[j,2:]-b[j,:2])+np.prod(b[k,2:]-b[k,:2])-cw*ch)>iou: ok=False;break
        if ok: keep.append(k)
    rows=[]
    for k in keep:
        B=(b[k]-[px,py,px,py])/np.array([nw/w,nh/h]*2); B=np.clip(B,0,[w,h,w,h]); n=0
        x0,y0=np.ceil(B[:2]-.5).astype(int); x1,y1=np.ceil(B[2:]-.5).astype(int)
        if seg:
            L=np.tensordot(co[k],o[1][0].astype(float),1); Z=bil(L,((np.arange(y0,y1)+.5)*nh/h+py)/4-.5,((np.arange(x0,x1)+.5)*nw/w+px)/4-.5); n=int((Z>0).sum())
        else: n=int((x1-x0)*(y1-y0))
        rows.append([*B,s[k],c[k],n])
    return np.array(rows)
meta={'names':"{0: 'red', 1: 'green'}",'task':'detect','imgsz':'[320, 320]','stride':'32'}
man=[]
for name,layout,seg,M in (('y8','v8',0,meta),('y8seg','v8',1,{**meta,'task':'segment'}),('y5','v5',0,{k:meta[k] for k in('names','stride')}),('y5seg','v5',1,meta),('ynms','nms',0,{**meta,'end2end':'True'}),('ynmsseg','nms',1,{**meta,'args':"{'batch': 1, 'nms': True}"})):
    model(name,320,layout,seg,M)
    for j,(w,h,n) in enumerate(((320,320,12),(500,371,14),(250,410,12))):
        img,P=scene(w,h,n,seed=j+3); x=detect(name,320,layout,seg,img); f=f'{name}_{j}'; img.tofile(f'{out}/{f}.rgb'); x.astype('f8').tofile(f'{out}/{f}.exp'); man.append(f'{name} {f} {w} {h} {len(x)}'); print(f,len(P),'discs',len(x),'found')
img,P=scene(2300,1700,300,seed=9); tifffile.imwrite(f'{out}/field.tif',img,photometric='rgb'); img.tofile(f'{out}/field.rgb'); np.array(P,'f8').tofile(f'{out}/field.exp'); man.append(f'y8seg field 2300 1700 {len(P)}'); print('field',len(P),'red',sum(p[3]==0 for p in P))
os.makedirs(f'{out}/hf/onnx',exist_ok=True); json.dump({'model_type':'rt_detr','id2label':{'0':'red','1':'green'}},open(f'{out}/hf/config.json','w')); json.dump({'do_normalize':False,'do_rescale':True,'rescale_factor':1/255,'size':{'height':320,'width':320}},open(f'{out}/hf/preprocessor_config.json','w'))
for name,layout,thr,iou,M in (('yolox','yolox',.3,.45,{}),('yoloxdec','yoloxd',.3,.45,{}),('rtdetr1','detr1',.5,0,{**meta,'description':'Ultralytics RT-DETR-l model'}),('hf/onnx/model','detrhf',.5,0,{}),('rtdetr3','detr3',.5,0,{})):
    model(name,320,layout,0,M)
    for j,(w,h,n) in enumerate(((320,320,12),(500,371,14),(250,410,12))):
        img,P=scene(w,h,n,seed=j+3); x=detect(name,320,layout,0,img,thr,iou); f=f'{os.path.basename(name)}_{j}'; img.tofile(f'{out}/{f}.rgb'); x.astype('f8').tofile(f'{out}/{f}.exp'); man.append(f'{name} {f} {w} {h} {len(x)}'); print(f,len(P),'discs',len(x),'found')
    if j: man.append(f'{name} field 2300 1700 300')
model('ypose',320,'v8',0,{**meta,'task':'pose'})
open(f'{out}/yolo.txt','w').write('\n'.join(man)+'\n')
