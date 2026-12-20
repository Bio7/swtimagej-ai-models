"""Reference data for CompareVolumes: 3D models made by hand, results of onnxruntime, numpy, scikit-image.
Arguments: the output folder. Needs: onnx onnxruntime numpy scipy scikit-image"""
import sys, json, numpy as np, onnx, onnxruntime as ort
from onnx import helper as H, TensorProto as T, numpy_helper as N
from scipy.ndimage import gaussian_filter, distance_transform_edt
from skimage.measure import label
from skimage.segmentation import watershed
out = sys.argv[1]; r = np.random.default_rng(5); man = []
def save(n, nodes, i, o, init):
    m = H.make_model(H.make_graph(nodes, 'g', [H.make_tensor_value_info('in', T.FLOAT, i)], [H.make_tensor_value_info('out', T.FLOAT, o)], init), opset_imports=[H.make_opsetid('', 17)]); m.ir_version = 8
    onnx.checker.check_model(m); onnx.save(m, f'{out}/{n}.onnx')
def W(n, *s): return N.from_array(r.normal(0, 1, s).astype('f4'), n)
def case(n, a, e, dz, kind, **k):
    json.dump(dict(name=n, **k), open(f'{out}/{n}.json', 'w')); a.astype('f4').tofile(f'{out}/{n}.src'); e.astype('f4').tofile(f'{out}/{n}.exp')
    man.append(f'{n} {a.shape[3]} {a.shape[2]} {a.shape[1]} {a.shape[0]} {dz} {kind}')
def run(n, a): return ort.InferenceSession(f'{out}/{n}.onnx', providers=['CPUExecutionProvider']).run(None, {'in': a[None].astype('f4')})[0][0]
def smooth(c, *s): return np.stack([gaussian_filter(r.normal(0, 1, s), (2, 4, 4)) * 100 for _ in range(c)])
def up(a, shape): # linear between the centres of the voxels
    for x, n in enumerate(shape):
        o = a.shape[x + 1]; p = np.clip((np.arange(n) + .5) * o / n - .5, 0, o - 1); i = p.astype(int); j = np.minimum(i + 1, o - 1); f = (p - i).reshape([-1 if k == x + 1 else 1 for k in range(4)])
        a = np.take(a, i, x + 1) * (1 - f) + np.take(a, j, x + 1) * f
    return a
# 1: classes, the output smaller in all directions, a stack in tiles (they must not be seen: a small field of view)
nodes = [H.make_node('Conv', ['in', 'a', 'ab'], ['h1'], kernel_shape=[2, 4, 4], strides=[2, 4, 4]), H.make_node('Tanh', ['h1'], ['h2']), H.make_node('Conv', ['h2', 'b'], ['out'], kernel_shape=[3, 3, 3], pads=[1] * 6)]
save('classes', nodes, [1, 2, 'd', 'h', 'w'], [1, 4, 'e', 'i', 'j'], [W('a', 6, 2, 2, 4, 4), W('ab', 6), W('b', 4, 6, 3, 3, 3)])
a = smooth(2, 44, 120, 152); p = (a - a.mean((1, 2, 3), keepdims=True)) / (a.std((1, 2, 3), keepdims=True) + 1e-6); e = up(run('classes', p).astype(float), a.shape[1:]).argmax(0)
case('classes', a, e, 1, 'classes', model='classes.onnx', input={'axes': 'bczyx', 'preprocessing': [{'id': 'zero_mean_unit_variance', 'axes': ['z', 'y', 'x']}]}, output={'type': 'classes'}, tiles={'size': 64, 'overlap': 16, 'multiple': 4, 'depth': 16, 'overlap_depth': 4, 'multiple_depth': 2})
# 2: a model with a fixed size, axes in another order (b x y z c), a stack with fewer slices: mirrored
nodes = [H.make_node('Transpose', ['in'], ['t'], perm=[0, 4, 3, 2, 1]), H.make_node('Conv', ['t', 'a'], ['h'], kernel_shape=[3, 3, 3], pads=[1] * 6), H.make_node('Tanh', ['h'], ['h2']), H.make_node('Transpose', ['h2'], ['out'], perm=[0, 4, 3, 2, 1])]
save('fixed', nodes, [1, 40, 32, 16, 1], [1, 40, 32, 16, 2], [W('a', 2, 1, 3, 3, 3)])
a = smooth(1, 11, 27, 33); p = np.pad(a, ((0, 0), (0, 5), (0, 5), (0, 7)), mode='reflect'); e = run('fixed', p.transpose(3, 2, 1, 0)).transpose(3, 2, 1, 0)[:, :11, :27, :33]
case('fixed', a, e, 1, 'map', model='fixed.onnx', input={'axes': 'bxyzc'}, output={'type': 'map'})
# cells with walls: the next of the points, dz: the distance of two slices in pixels
def cells(d, h, w, dz, n, inside, thick=3):
    P = np.c_[r.uniform(0, d * dz, 4000), r.uniform(0, h, 4000), r.uniform(0, w, 4000)]; Q = []
    for q in P:
        if len(Q) < n and all(np.linalg.norm(q - x) > 24 for x in Q): Q.append(q)
    g = np.stack(np.meshgrid((np.arange(d) + .5) * dz, np.arange(h) + .5, np.arange(w) + .5, indexing='ij'), -1); D = np.stack([np.linalg.norm(g - q, axis=-1) for q in Q]); o = np.sort(D, 0); t = D.argmin(0) + 1
    wall = np.exp(-((o[1] - o[0]) / thick) ** 2); m = o[0] < 17 if inside else np.ones(t.shape, bool); return t * m, wall, m
two = [H.make_node('Identity', ['in'], ['out'])]; save('two', two, [1, 2, 'd', 'h', 'w'], [1, 2, 'd', 'h', 'w'], []); save('one', two, [1, 1, 'd', 'h', 'w'], [1, 1, 'd', 'h', 'w'], [])
# 3: objects and borders, as scikit-image
t, wall, m = cells(30, 130, 150, 2, 60, True, 8); o = gaussian_filter(m.astype(float), 1); b = np.clip(wall * m + r.normal(0, .03, m.shape), 0, 1); a = np.stack([o, b]).astype('f4'); o, b = a
s = watershed(b, label((o > .5) & (o - b > .5)), mask=o > .5); c = np.bincount(s.ravel()); s[c[s] < 20] = 0
case('two', a, s, 2, 'same', model='two.onnx', input={'axes': 'bczyx'}, output={'type': 'boundaries'}, tiles={'size': 64, 'depth': 16, 'overlap': 0, 'overlap_depth': 0})
# 4: walls alone, with holes: as many cells as points
t, wall, m = cells(34, 140, 150, 2.5, 70, False); g = np.ones(t.shape); Z, Y, X = np.nonzero(wall > .9)
for k in r.integers(0, len(Z), 60): g[max(0, Z[k] - 1):Z[k] + 2, max(0, Y[k] - 2):Y[k] + 3, max(0, X[k] - 2):X[k] + 3] = .1
case('one', (wall * g)[None], t, 2.5, 'cells', model='one.onnx', input={'axes': 'bczyx'}, output={'type': 'boundaries', 'objects': -1, 'borders': 0}, tiles={'size': 64, 'depth': 16, 'overlap': 0, 'overlap_depth': 0})
open(f'{out}/volumes.txt', 'w').write('\n'.join(man)); print('\n'.join(man)); print(len(np.unique(s)) - 1, 'objects', len(np.unique(t)), 'cells')
