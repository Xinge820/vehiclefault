"""Check forward compatibility of the 205-column December preprocessor with the TF graph."""
import argparse
import json
from pathlib import Path
import sys


def prepare(out):
    import numpy as np
    import pandas as pd
    import torch
    truck = Path('/mnt/e/truck')
    sys.path.insert(0, str(truck))
    from src.proposed.data.preprocess_scania4class import ScaniaTransformerPreprocessor
    state = torch.load(truck / 'models/proposed/preproc_state_1204_v3.pt', map_location='cpu', weights_only=False)
    prep = ScaniaTransformerPreprocessor(patch_len=state['patch_len'], stride=state['stride'],
        max_patches=state['max_patches'],counter_window_size=state['counter_window_size'])
    prep.diff_scaler.mean_ = state['diff_scaler_mean']
    prep.diff_scaler.scale_ = state['diff_scaler_scale']
    prep.spec_vocab = state['spec_vocab']
    prep.spec_num_classes = state['spec_num_classes']
    prep.is_fitted = True
    data = Path(__file__).resolve().parents[4] / 'dataset/scania'
    specs = pd.read_csv(data / 'test_specifications.csv')
    ids = sorted(specs.vehicle_id.unique())[:32]
    chunks = pd.read_csv(data / 'test_operational_readouts.csv', chunksize=20000)
    frame = pd.concat([c[c.vehicle_id.isin(ids)] for c in chunks],ignore_index=True)
    sorted_frame, features, _ = prep._build_features(frame, specs.loc[specs.vehicle_id.isin(ids)])
    if not np.isfinite(features).all() or features.shape[1] != 205:
        raise ValueError('Invalid candidate feature matrix')
    padded = np.zeros((len(ids),303,205),dtype=np.float32)
    for i,bid in enumerate(ids):
        sequence = features[sorted_frame.vehicle_id.to_numpy()==bid][-303:]
        if not len(sequence): raise ValueError('Missing history')
        padded[i,:len(sequence)] = sequence
    np.savez(out,x=padded,ids=np.asarray(ids))


def infer(inp, dest):
    import numpy as np
    import tensorflow as tf
    here=Path(__file__).resolve().parent
    data=np.load(inp); x=data['x']; ids=data['ids']
    config=tf.ConfigProto(intra_op_parallelism_threads=2,inter_op_parallelism_threads=2)
    with tf.Session(config=config) as sess:
        saver=tf.train.import_meta_graph(str(here/'weights/best_model.meta'), clear_devices=True)
        saver.restore(sess,str(here/'weights/best_model'))
        variables=sess.run(tf.report_uninitialized_variables())
        if len(variables): raise ValueError('Uninitialized variables after restoration')
        output=sess.run('ddh_scania/Output/Softmax:0',feed_dict={'ddh_scania/batch_size:0':len(x),
            'ddh_scania/Placeholder_1:0':1., 'ddh_scania/Placeholder_5:0':x,
            'ddh_scania/Placeholder_6:0':np.zeros_like(x)})
    if output.shape!=(len(x),40) or not np.isfinite(output).all() or not np.allclose(output.sum(axis=1),1,atol=1e-5):
        raise ValueError('Non-finite or invalid categorical output')
    report={'runtime':tf.__version__, 'source':'official test, first 32 sorted vehicle IDs', 'vehicles':ids.tolist(),
            'input_shape':list(x.shape),'output_shape':list(output.shape),'max_probability_sum_error':float(np.abs(output.sum(axis=1)-1).max()),
            'unique_argmax_bins':np.unique(output.argmax(axis=1)).tolist(), 'min_probability':float(output.min()),'max_probability':float(output.max())}
    dest.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('command',choices=['prepare','infer']); parser.add_argument('data',type=Path)
    parser.add_argument('--report',type=Path); a=parser.parse_args()
    if a.command=='prepare': prepare(a.data)
    else: infer(a.data,a.report)
