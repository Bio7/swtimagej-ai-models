"""Makes the images and models of the folder examples. All images are simulated, the models are trained with them or
made by hand: no data of others is used.

    python make_examples.py <folder examples> <folder for the training>

Needs Python with stardist, tensorflow, onnx, scipy, tifffile. The trained models are kept in the second folder."""
import json
import os
import sys
import numpy as np
import onnx
import tifffile
from onnx import TensorProto, helper as H, numpy_helper as N
from scipy.ndimage import gaussian_filter

OUT, WORK = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])


def folder(name):
    os.makedirs(os.path.join(OUT, name), exist_ok=True)
    return os.path.join(OUT, name)


def save(d, name, nodes, shape, out, values, meta={}):
    g = H.make_graph(nodes, name, [H.make_tensor_value_info('input', TensorProto.FLOAT, shape)], [H.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in out],
                     [N.from_array(np.asarray(v), k) for k, v in values.items()])
    m = H.make_model(g, opset_imports=[H.make_opsetid('', 17)], producer_name='make_examples')
    m.ir_version = 8
    for k, v in meta.items():
        e = m.metadata_props.add()
        e.key, e.value = k, v
    onnx.checker.check_model(m)
    onnx.save(m, f'{d}/{name}.onnx')


def describe(d, name, **k):
    with open(f'{d}/{name}.json', 'w') as f:
        json.dump(dict(name=k.pop('title'), model=name + '.onnx', license='EPL-2.0', **k), f, indent=2)


def tiff(d, name, a, **meta):
    size = meta.pop('size', None)
    tifffile.imwrite(f'{d}/{name}.tif', a, imagej=True, resolution=(1 / size, 1 / size) if size else None, metadata=meta)


def gauss(n, s):
    x = np.arange(n) - n // 2
    g = np.exp(-x ** 2 / 2 / s ** 2)
    return (g / g.sum()).astype('f4')


# ---- nuclei: ellipses or ellipsoids, some touch each other

def nuclei(r, shape, n, radii, flat=1):
    grid, labels, k = np.indices(shape), np.zeros(shape, 'u2'), 0
    scale = np.array([flat, 1, 1])[-len(shape):]
    for _ in range(n):
        c = [r.uniform(0, s) for s in shape]
        q = np.linalg.qr(r.normal(size=(len(shape),) * 2))[0]
        p = np.stack([(g - x) * a for g, x, a in zip(grid, c, scale)], -1) @ q
        m = ((p / r.uniform(*radii, len(shape))) ** 2).sum(-1) < 1
        if (labels[m] > 0).mean() < .12:
            k += 1
            labels[m & (labels == 0)] = k
    bright = np.r_[0, r.uniform(.5, 1, k)][labels]
    image = gaussian_filter(bright, 1 / scale) * 800 + 100 + r.normal(0, 60, shape)
    return image.clip(0).astype('u2'), labels


def normal(x):
    lo, hi = np.percentile(x, [1, 99.8])
    return ((x - lo) / (hi - lo + 1e-6)).astype('f4')


def stardist(name, title, dims):
    from stardist import Rays_GoldenSpiral
    from stardist.models import Config2D, Config3D, StarDist2D, StarDist3D
    import stardist2onnx
    r, d, base = np.random.default_rng(dims), folder(name), f'{WORK}/models'
    flat, model = 2, 'nuclei' + str(dims) + 'd'
    if not os.path.exists(f'{base}/{model}/thresholds.json'):
        data = [nuclei(r, (160, 160), 30, (7, 13)) if dims == 2 else nuclei(r, (32, 96, 96), 60, (7, 12), flat) for _ in range(24 if dims == 2 else 12)]
        X, Y = [normal(i) for i, _ in data], [l for _, l in data]
        common = dict(train_batch_size=2, train_epochs=4, train_steps_per_epoch=150, train_tensorboard=False, unet_n_filter_base=16)
        if dims == 2:
            c = Config2D(n_rays=32, grid=(2, 2), train_patch_size=(96, 96), net_conv_after_unet=32, **common)
        else:
            c = Config3D(rays=Rays_GoldenSpiral(64, anisotropy=(flat, 1, 1)), anisotropy=(flat, 1, 1), grid=(1, 2, 2), train_patch_size=(24, 64, 64), unet_n_depth=2, net_conv_after_unet=32, **common)
        m = (StarDist2D if dims == 2 else StarDist3D)(c, name=model, basedir=base)
        m.train(X[:-2], Y[:-2], validation_data=(X[-2:], Y[-2:]))
        m.optimize_thresholds(X[-2:], Y[-2:])
    stardist2onnx.main(f'{base}/{model}', d)
    with open(f'{d}/{model}.json') as f:
        j = json.load(f)
    j.pop('model'), j.pop('name')
    describe(d, model, title=title, description='Trained with simulated nuclei only, not for real images', **j)
    r = np.random.default_rng(100 + dims)
    image, labels = nuclei(r, (400, 500), 150, (7, 13)) if dims == 2 else nuclei(r, (34, 150, 180), 190, (7, 12), flat)
    tiff(d, 'nuclei', image, axes='YX' if dims == 2 else 'ZYX', unit='um', size=.25, **({} if dims == 2 else dict(spacing=.5)))
    m = (StarDist2D if dims == 2 else StarDist3D)(None, name=model, basedir=base)
    result, _ = m.predict_instances(normal(image), show_tile_progress=False)
    result.astype('i4').tofile(f'{WORK}/{model}.labels')
    print(name, 'simulated', len(np.unique(labels)) - 1, 'StarDist', len(np.unique(result)) - 1)


# ---- land cover: the class with the next colour, after a smoothing

def land():
    d, r, (h, w) = folder('3-land-cover'), np.random.default_rng(5), (600, 800)
    names = ['water', 'soil', 'grass', 'shrub', 'tree']
    colors = np.array([[40, 80, 130], [170, 135, 95], [130, 175, 80], [95, 125, 50], [30, 75, 35]])
    height = gaussian_filter(r.normal(size=(h, w)), 45, mode='wrap')
    height = height.argsort(None).argsort().reshape(h, w) / (h * w)
    truth = np.digitize(height, [.12, .3, .65, .8])
    image = colors[truth] + r.normal(0, 14, (h, w, 1)) + r.normal(0, 8, (h, w, 3))
    tiff(d, 'landscape', image.clip(0, 255).astype('u1'), axes='YXS', unit='m', size=.1)
    c, g = colors / 255, gauss(9, 2)
    blur = np.zeros((3, 1, 9, 9), 'f4') + g[:, None] * g
    nodes = [H.make_node('Pad', ['input', 'pads'], ['p'], mode='edge'), H.make_node('Conv', ['p', 'blur'], ['b'], group=3, kernel_shape=[9, 9]), H.make_node('Conv', ['b', 'w', 'o'], ['scores'])]
    save(d, 'landcover', nodes, [1, 3, 'h', 'w'], [('scores', [1, 5, 'h', 'w'])],
         dict(pads=np.array([0, 0, 4, 4, 0, 0, 4, 4]), blur=blur, w=(200 * c)[..., None, None].astype('f4'), o=(-100 * (c ** 2).sum(1)).astype('f4')))
    describe(d, 'landcover', title='Land cover by colour', description='Made by hand for the simulated landscape', input=dict(axes='bcyx', preprocessing=[dict(id='scale_linear', gain=1 / 255)]),
             output=dict(type='classes', activation='softmax', classes=[dict(name=n, color='#%02x%02x%02x' % tuple(x)) for n, x in zip(names, colors.tolist())]), tiles=dict(size=512, overlap=16))
    print('land: percent', dict(zip(names, (np.bincount(truth.ravel()) / h / w * 100).round(1).tolist())))


# ---- the peaks of a chromatogram: the smoothed signal above the mean of its surroundings

def peaks():
    d, r, x = folder('4-chromatogram'), np.random.default_rng(6), np.arange(5000.)
    parts = ((900, 400, 12), (500, 520, 15), (1500, 1800, 25), (700, 3100, 40), (300, 3700, 14), (250, 4400, 10))
    signal = sum(a * np.exp(-(x - c) ** 2 / 2 / s ** 2) for a, c, s in parts) + r.normal(0, 3, 5000) + 50 + x / 100
    tiff(d, 'chromatogram', signal[None].astype('f4'), axes='YX')
    k = np.full(801, -1 / 801, 'f4')
    k[384:417] += gauss(33, 4)
    save(d, 'peaks', [H.make_node('Pad', ['input', 'pads'], ['p'], mode='edge'), H.make_node('Conv', ['p', 'k', 'o'], ['scores'], kernel_shape=[801])], [1, 1, 'x'], [('scores', [1, 2, 'x'])],
         dict(pads=np.array([0, 0, 400, 0, 0, 400]), k=np.stack([0 * k, 400 * k])[:, None], o=np.array([0, -12], 'f4')))
    describe(d, 'peaks', title='Peak finder', description='Made by hand', input=dict(axes='bcx', preprocessing=[dict(id='scale_range', min_percentile=0, max_percentile=100)]),
             output=dict(type='classes', activation='softmax', min_size=5, classes=['background', dict(name='peak', color='#d62728')]), tiles=dict(size=65536))
    print('peaks:', len(parts))


# ---- cells in a stack: the walls between them

def cells():
    d, r, (n, h, w), flat = folder('5-plant-cells-3d'), np.random.default_rng(8), (34, 140, 160), 2
    points = []
    for q in zip(r.uniform(0, n * flat, 5000), r.uniform(0, h, 5000), r.uniform(0, w, 5000)):
        if len(points) < 70 and all(np.linalg.norm(np.subtract(q, p)) > 24 for p in points):
            points.append(q)
    grid = np.stack(np.meshgrid((np.arange(n) + .5) * flat, np.arange(h) + .5, np.arange(w) + .5, indexing='ij'), -1)
    two = np.sort(np.stack([np.linalg.norm(grid - p, axis=-1) for p in points]), 0)[:2]
    wall = np.exp(-((two[1] - two[0]) / 3) ** 2)
    tiff(d, 'cells', (wall * 160 + 20 + r.normal(0, 15, wall.shape)).clip(0, 255).astype('u1'), axes='ZYX', unit='um', size=.25, spacing=.5)
    gz, g = gauss(3, .6), gauss(5, 1)
    blur = (gz[:, None, None] * g[:, None] * g)[None, None]
    nodes = [H.make_node('Pad', ['input', 'pads'], ['p'], mode='edge'), H.make_node('Conv', ['p', 'blur', 'o'], ['c'], kernel_shape=[3, 5, 5]), H.make_node('Sigmoid', ['c'], ['walls'])]
    save(d, 'walls', nodes, [1, 1, 'd', 'h', 'w'], [('walls', [1, 1, 'd', 'h', 'w'])], dict(pads=np.array([0, 0, 1, 2, 2, 0, 0, 1, 2, 2]), blur=blur * 10, o=np.array([-5], 'f4')))
    describe(d, 'walls', title='Cell walls', description='Made by hand for the simulated cells', input=dict(axes='bczyx', preprocessing=[dict(id='scale_range', min_percentile=1, max_percentile=99)]),
             output=dict(type='boundaries', objects=-1, borders=0))
    print('cells:', len(points))


# ---- plants in a field: a detection model with the outputs of the YOLO models for boxes; it searches green and red discs

def plants():
    d, r, (h, w), side, step, window = folder('6-plant-counting'), np.random.default_rng(9), (1000, 1400), 320, 8, 40
    image, found = np.array([60, 48, 36]) + r.normal(0, 5, (h, w, 3)), []
    Y, X = np.mgrid[:h, :w] + .5
    while len(found) < 110:
        R = r.uniform(9, 15)
        x, y = r.uniform(R + 2, w - R - 2), r.uniform(R + 2, h - R - 2)
        if all(np.hypot(x - p[0], y - p[1]) > R + p[2] + 36 for p in found):
            found.append((x, y, R, int(r.uniform() < .35)))
            image[np.hypot(X - x, Y - y) <= R] = (235, 40, 50) if found[-1][3] else (40, 235, 50)
    tiff(d, 'field', gaussian_filter(image, (.6, .6, 0)).clip(0, 255).astype('u1'), axes='YXS', unit='m', size=.005)
    n, c = side // step, np.arange(window) - (window - 1) / 2
    X, Y = np.meshgrid(c, c)
    one, zero = np.ones((window, window)), np.zeros((window, window))
    kernel = np.stack([[zero, one, zero], [one, zero, zero], [X, X, zero], [Y, Y, zero]]).astype('f4')
    gx, gy = np.meshgrid((np.arange(n) + .5) * step, (np.arange(n) + .5) * step)
    f = np.float32
    values = dict(dark=f(.5), kernel=kernel, flat=np.array([1, 4, -1]), two=np.array([2, 2]), channel=np.array([1]), little=f(.01), centre=np.stack([gx.ravel(), gy.ravel()])[None].astype('f4'),
                  area=f(1 / np.pi / (235 / 255 - .5)), double=f(2), gain=f(.08), ten=f(10), away=f(.1), five=f(5))
    nodes = [H.make_node(*a, **k) for a, k in (
        (('Sub', ['input', 'dark'], ['a']), {}), (('Relu', ['a'], ['bright']), {}),
        (('Conv', ['bright', 'kernel'], ['sums']), dict(kernel_shape=[window] * 2, strides=[step] * 2, pads=[(window - step) // 2] * 4)),
        (('Reshape', ['sums', 'flat'], ['s']), {}), (('Split', ['s', 'two'], ['mass', 'moment']), dict(axis=1)), (('ReduceSum', ['mass', 'channel'], ['total']), dict(keepdims=1)),
        (('Add', ['total', 'little'], ['total1']), {}), (('Div', ['moment', 'total1'], ['shift']), {}), (('Add', ['centre', 'shift'], ['xy']), {}),
        (('Mul', ['total', 'area'], ['r2']), {}), (('Sqrt', ['r2'], ['radius']), {}), (('Mul', ['radius', 'double'], ['size']), {}), (('Concat', ['size', 'size'], ['wh']), dict(axis=1)),
        (('Mul', ['shift', 'shift'], ['q']), {}), (('ReduceSum', ['q', 'channel'], ['q1']), dict(keepdims=1)), (('Mul', ['q1', 'away'], ['q2']), {}), (('Add', ['q2', 'five'], ['less']), {}),
        (('Mul', ['mass', 'gain'], ['m']), {}), (('Min', ['m', 'ten'], ['m1']), {}), (('Sub', ['m1', 'less'], ['m2']), {}), (('Sigmoid', ['m2'], ['score']), {}),
        (('Concat', ['xy', 'wh', 'score'], ['boxes']), dict(axis=1)))]
    save(d, 'plants', nodes, [1, 3, side, side], [('boxes', [1, 6, n * n])], values)
    describe(d, 'plants', title='Plants and flowers', description='Made by hand for the simulated field', input=dict(axes='bcyx', channels=3, preprocessing=[dict(id='scale_linear', gain=1 / 255)]),
             output=dict(type='yolo', threshold=.25, classes=[dict(name='plant', color='#2ca02c'), dict(name='flower', color='#d62728')]), tiles=dict(size=side, overlap=48, fit=False))
    print('plants:', sum(p[3] == 0 for p in found), 'flowers:', sum(p[3] for p in found))


land()
peaks()
cells()
plants()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
stardist('1-nuclei-2d', 'StarDist for simulated nuclei', 2)
stardist('2-nuclei-3d', 'StarDist 3D for simulated nuclei', 3)
