"""Converts a StarDist model (2D or 3D) to ONNX, with its description for the plugin.

    python stardist2onnx.py <folder of the model> [<output folder>]

The folder is the one StarDist has saved: config.json, weights_best.h5 and thresholds.json.
Or one with rdf.yaml and stardist_weights.h5 of a StarDist model from bioimage.io (needs pyyaml).
Needs Python with stardist, tensorflow and onnx (pip install onnx). Only open models that you trust."""
import json
import os
import shutil
import sys
import tempfile
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from stardist.models import StarDist2D, StarDist3D


def convert(keras, dims, rays):
    nodes, weights, names = [], [], {}

    def weight(name, value):
        weights.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def node(kind, inputs, name, **options):
        nodes.append(helper.make_node(kind, inputs, [name], name=name, **options))
        return name

    def activation(layer, x, name):
        kind = layer.activation.__name__
        kinds = dict(relu='Relu', sigmoid='Sigmoid', tanh='Tanh', elu='Elu')
        if kind == 'linear':
            return x
        if kind == 'softmax':
            return node('Softmax', [x], name, axis=1)
        if kind not in kinds:
            raise SystemExit(f'The activation {kind} is not supported')
        return node(kinds[kind], [x], name)

    def padding(layer):
        return 'SAME_UPPER' if layer.padding == 'same' else 'VALID'

    first, last = [0, dims + 1, *range(1, dims + 1)], [0, *range(2, dims + 2), 1]
    for layer in keras.layers:
        kind, name = type(layer).__name__, layer.name
        source = layer.input if isinstance(layer.input, list) else [layer.input]
        if kind == 'InputLayer':
            names[layer.output.name] = node('Transpose', ['input'], 'channels_first', perm=first)
            continue
        x = [names[s.name] for s in source]
        if kind in ('Conv2D', 'Conv3D'):
            if layer.groups != 1:
                raise SystemExit('Convolutions with groups are not supported')
            w = layer.get_weights()
            inputs = [x[0], weight(name + '_w', w[0].transpose(dims + 1, dims, *range(dims)))]
            if layer.use_bias:
                inputs.append(weight(name + '_b', w[1]))
            y = node('Conv', inputs, name + '_conv', kernel_shape=list(layer.kernel_size), strides=list(layer.strides),
                     dilations=list(layer.dilation_rate), auto_pad=padding(layer))
            y = activation(layer, y, name)
        elif kind in ('MaxPooling2D', 'MaxPooling3D'):
            y = node('MaxPool', x, name, kernel_shape=list(layer.pool_size), strides=list(layer.strides), auto_pad=padding(layer))
        elif kind in ('UpSampling2D', 'UpSampling3D'):
            if getattr(layer, 'interpolation', 'nearest') != 'nearest':
                raise SystemExit('Only upsampling with the nearest pixel is supported')
            y = node('Resize', [x[0], '', weight(name + '_s', np.array([1, 1, *layer.size], 'f4'))], name, mode='nearest',
                     coordinate_transformation_mode='asymmetric', nearest_mode='floor')
        elif kind == 'BatchNormalization':
            w = dict((v.name.split('/')[-1].split(':')[0], v.numpy()) for v in layer.weights)
            n = len(w['moving_mean'])
            y = node('BatchNormalization', [x[0], weight(name + '_g', w.get('gamma', np.ones(n, 'f4'))), weight(name + '_b', w.get('beta', np.zeros(n, 'f4'))),
                                            weight(name + '_m', w['moving_mean']), weight(name + '_v', w['moving_variance'])], name, epsilon=float(layer.epsilon))
        elif kind == 'Concatenate':
            y = node('Concat', x, name, axis=1)
        elif kind == 'Add':
            y = node('Sum', x, name)
        elif kind == 'Activation':
            y = activation(layer, x[0], name)
        elif kind in ('Dropout', 'SpatialDropout2D', 'SpatialDropout3D'):
            y = x[0]
        else:
            raise SystemExit(f'The layer {kind} is not supported')
        names[layer.output.name] = y
    # the probability and the distances in one output; the classes of models with several are left out
    node('Concat', [names[o.name] for o in keras.outputs[:2]], 'joined', axis=1)
    node('Transpose', ['joined'], 'output', perm=last)
    axes = ['z', 'y', 'x'][-dims:]
    graph = helper.make_graph(nodes, 'stardist', [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, *axes, keras.inputs[0].shape[-1]])],
                              [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, *['o' + a for a in axes], rays + 1])], weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def unpack(folder, temporary):
    """The files of a model from bioimage.io as StarDist saves them"""
    import yaml
    for n in ('rdf.yaml', 'bioimageio.yaml'):
        if os.path.exists(os.path.join(folder, n)):
            with open(os.path.join(folder, n)) as f:
                star = (yaml.safe_load(f).get('config') or {}).get('stardist')
            if not star or 'config' not in star:
                raise SystemExit('This is not a StarDist model: ' + folder)
            new = os.path.join(temporary, os.path.basename(folder))
            os.makedirs(new)
            shutil.copy(os.path.join(folder, os.path.basename(star['weights'])), os.path.join(new, 'weights_best.h5'))
            for file, content in (('config.json', star['config']), ('thresholds.json', star['thresholds'])):
                with open(os.path.join(new, file), 'w') as f:
                    json.dump(content, f)
            return new
    raise SystemExit('There is no config.json or rdf.yaml in ' + folder)


def main(folder, out):
    folder, out = os.path.abspath(folder), os.path.abspath(out)
    if os.path.exists(os.path.join(folder, 'config.json')):
        write(folder, out)
    else:
        with tempfile.TemporaryDirectory() as temporary:
            write(unpack(folder, temporary), out)


def write(folder, out):
    name = os.path.basename(folder)
    with open(os.path.join(folder, 'config.json')) as f:
        dims = json.load(f)['n_dim']
    model = (StarDist3D if dims == 3 else StarDist2D)(None, name=name, basedir=os.path.dirname(folder))
    config = model.config
    os.makedirs(out, exist_ok=True)
    onnx.save(convert(model.keras_model, dims, config.n_rays), os.path.join(out, name + '.onnx'))
    axes = 'zyx'[-dims:]
    multiple = dict(zip(axes, model._axes_div_by(axes.upper())))
    overlap = dict(zip(axes, model._axes_tile_overlap(axes.upper())))
    side = max(multiple['y'], multiple['x'])
    tiles = dict(size=256 if dims == 3 else 1024, overlap=int(max(overlap['y'], overlap['x'], 32)), multiple=int(side))
    output = dict(type='stardist', threshold=float(model.thresholds.prob), overlap_threshold=float(model.thresholds.nms))
    if dims == 3:
        rays = config.rays_json
        if rays['name'] != 'Rays_GoldenSpiral':
            raise SystemExit(f'Rays of the type {rays["name"]} are not supported')
        output['anisotropy'] = [float(a) for a in rays['kwargs'].get('anisotropy') or (1, 1, 1)]
        tiles.update(depth=max(64, 3 * int(overlap['z'])), overlap_depth=int(overlap['z']), multiple_depth=int(multiple['z']))
    scale = dict(id='scale_range', min_percentile=1, max_percentile=99.8, axes=list(axes)) # as in the examples of StarDist
    description = dict(name=name, model=name + '.onnx', input=dict(axes='b' + axes + 'c', channels=int(config.n_channel_in), preprocessing=[scale]), output=output, tiles=tiles)
    with open(os.path.join(out, name + '.json'), 'w') as f:
        json.dump(description, f, indent=2)
    print('Written:', os.path.join(out, name + '.onnx'), 'and', name + '.json')


if __name__ == '__main__':
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else sys.argv[1])
