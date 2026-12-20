"""Reference data for CompareVolumes: small StarDist models for stacks, trained on simulated nuclei, with the results of
the stardist package. Arguments: the output folder, steps of the training (e.g. 600). Needs: stardist tensorflow onnx scipy"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'tools'))
from scipy.ndimage import gaussian_filter
from stardist import Rays_GoldenSpiral
from stardist.models import Config3D, StarDist3D
from stardist.nms import non_maximum_suppression_3d
from stardist.geometry import polyhedron_to_label
import stardist2onnx
out, steps = os.path.abspath(sys.argv[1]), int(sys.argv[2]); r = np.random.default_rng(3); man = []
def nuclei(shape, n, a): # flat ellipsoids: a slice is a voxels thick
    l = np.zeros(shape, 'u2'); Z, Y, X = np.indices(shape); k = 0
    for _ in range(n):
        c = [r.uniform(0, s) for s in shape]; q = np.linalg.qr(r.normal(size=(3, 3)))[0]; R = r.uniform(7, 12, 3); p = np.stack([(Z - c[0]) * a, Y - c[1], X - c[2]], -1) @ q
        m = ((p / R) ** 2).sum(-1) < 1
        if (l[m] > 0).mean() < .12: k += 1; l[m & (l == 0)] = k
    b = np.r_[0, r.uniform(.5, 1, k)][l]; i = gaussian_filter(b, (1 / a, 1, 1)) * 800 + 100 + r.normal(0, 60, shape); return i.astype('f4'), l
def norm(x): lo, hi = np.percentile(x, [1, 99.8]); return (x - lo) / (hi - lo + 1e-6)
def case(n, img, lab, kind='same'): img.astype('f4').tofile(f'{out}/{n}.src'); lab.astype('f4').tofile(f'{out}/{n}.exp'); d, h, w = img.shape; man.append(f'{n} {w} {h} {d} 1 1 {kind}')
def train(n, a, grid, backbone, shape, rays, **k):
    data = [nuclei(shape, 60, a) for _ in range(12)]; X = [norm(i) for i, _ in data]; Y = [l for _, l in data]
    c = Config3D(rays=Rays_GoldenSpiral(rays, anisotropy=(a, 1, 1)), anisotropy=(a, 1, 1), grid=grid, backbone=backbone, train_patch_size=(24, 64, 64), train_batch_size=2, train_epochs=4, train_steps_per_epoch=steps // 4,
                 train_tensorboard=False, train_sample_cache=True, **k)
    m = StarDist3D(c, name=n, basedir=out + '/models'); m.train(X[:-2], Y[:-2], validation_data=(X[-2:], Y[-2:])); m.optimize_thresholds(X[-2:], Y[-2:]); m = StarDist3D(None, name=n, basedir=out + '/models')
    stardist2onnx.main(f'{out}/models/{n}', out)
    i, t = nuclei((34, 150, 181), 190, a); l, p = m.predict_instances(norm(i), show_tile_progress=False); case(n, i, l); print(n, 'found', len(p['prob']), 'of', len(np.unique(t)) - 1, flush=True)
    # in tiles: nearly the same, the normalisation is of the whole stack
    j = json.load(open(f'{out}/{n}.json')); o, q = j['tiles']['overlap'], j['tiles']['overlap_depth']; j['tiles'].update(size=2 * o + 16, depth=q + 8); json.dump(j, open(f'{out}/{n}tiles.json', 'w')); case(n + 'tiles', i, l, 'cells')
    # the same without the choice of the thresholds: more overlaps to decide
    i = i[:20, :90, :100]; l, p = m.predict_instances(norm(i), prob_thresh=.2, nms_thresh=.1, show_tile_progress=False); j = json.load(open(f'{out}/{n}.json')); j['output'].update(threshold=.2, overlap_threshold=.1)
    json.dump(j, open(f'{out}/{n}low.json', 'w')); case(n + 'low', i, l); print(n, 'low', len(p['prob']), flush=True)
train('unet', 2, (1, 2, 2), 'unet', (32, 96, 96), 64, unet_n_filter_base=16, net_conv_after_unet=32, unet_n_depth=2)
train('resnet', 2, (2, 4, 4), 'resnet', (32, 96, 96), 96, resnet_n_blocks=3, resnet_n_filter_base=16, net_conv_after_resnet=32)
open(f'{out}/volumes.txt', 'w').write('\n'.join(man)); print('\n'.join(man))
