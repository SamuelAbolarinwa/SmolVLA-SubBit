"""Small paired LIBERO sample with verified temporal alignment."""
from collections import defaultdict
import torch
from safetensors.torch import load_file
from .assets import DATA, META, STATS, fetch

CAMERAS = ('videos/observation.images.image','videos/observation.images.image2')


def frames(path, indices):
    import av
    wanted = set(indices)
    with av.open(str(path)) as f:
        stream = f.streams.video[0]
        if float(stream.average_rate) != 10.:
            raise ValueError("Expected 10 Hz video")
        start = max(0,min(wanted)-2)
        f.seek(int(start/10/stream.time_base),stream=stream,backward=True)
        for frame in f.decode(stream):
            pos = frame.pts * frame.time_base * 10
            if pos in wanted:
                rgb = torch.from_numpy(frame.to_ndarray(format='rgb24'))
                if rgb.shape != (256,256,3):
                    raise ValueError("Unexpected frame shape")
                yield int(pos), rgb.permute(2,0,1).float()/255.
                wanted.remove(pos)
                if not wanted:
                    return
    raise ValueError(f"Missing video frames in {path}: {wanted}")


def collect(root, cfg):
    import pyarrow.parquet as pq
    train,probe = cfg['calibration'],cfg['probe']
    if not train or not probe or len(set(train+probe)) != len(train+probe):
        raise ValueError("Require non-overlapping episode IDs")
    dst = fetch(root, DATA, [META,'meta/tasks.parquet'])
    meta = {r['episode_index']:r for r in pq.read_table(dst/META).to_pylist()}
    tasks = {r['task_index']:r['__index_level_0__'] for r in pq.read_table(dst/'meta/tasks.parquet').to_pylist()}

    def path(ep,key):
        r = meta[ep]
        suffix = 'parquet' if key=='data' else 'mp4'
        return f"{key}/chunk-{r[key+'/chunk_index']:03d}/file-{r[key+'/file_index']:03d}.{suffix}"

    fetch(root, DATA, [path(e,k) for e in train+probe for k in ('data',*CAMERAS)])
    samples = []
    requests = defaultdict(dict)
    for ep in train+probe:
        rows = [r for r in pq.read_table(dst/path(ep,'data')).to_pylist() if r['episode_index']==ep]
        if len(rows) != meta[ep]['length'] or any(r['frame_index']!=i for i,r in enumerate(rows)):
            raise ValueError(f"Incorrect frame sequence for episode {ep}")
        for fraction in cfg['fractions']:
            i = round(fraction*(len(rows)-10))
            if not (0 <= fraction <= 1 and 0 <= i <= len(rows)-10):
                raise ValueError("Invalid frame fraction")
            r = rows[i]
            task = r['task_index']
            if not 20<=task<=29 or 'basket' not in tasks[task]:
                raise ValueError("Expected an Object task in the pinned dataset")
            item = dict(ep=ep, frame=i, task=task, instruction=tasks[task],
                        split='calibration' if ep in train else 'probe',
                        state=torch.tensor(r['observation.state']),
                        gt=torch.tensor([x['action'] for x in rows[i:i+10]]))
            samples.append(item)
            for number,key in enumerate(CAMERAS,1):
                t = meta[ep][key+'/from_timestamp'] + r['timestamp']
                if abs(t*10-round(t*10))>.01:
                    raise ValueError("Timestamp drift")
                req = requests[path(ep,key)]
                if round(t*10) in req:
                    raise ValueError("Repeated video frame")
                req[round(t*10)] = (item,number)
    for name, req in requests.items():
        for i,img in frames(dst/name,req):
            item,number = req[i]
            item[f'camera{number}'] = img
    return samples


def normalise(samples, model_dir, tokenizer, seed):
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
    stats = load_file(model_dir/STATS)
    for item in samples:
        enc = tokenizer([item['instruction'].rstrip()+'\n'],padding='max_length',
                        max_length=48,truncation=True,return_tensors='pt',padding_side='right')
        state = (item['state']-stats['observation.state.mean'])/(stats['observation.state.std']+1e-8)
        item['batch'] = {OBS_STATE:state[None], OBS_LANGUAGE_TOKENS:enc.input_ids,
                         OBS_LANGUAGE_ATTENTION_MASK:enc.attention_mask.bool(),
                         **{f'observation.images.camera{i}':item[f'camera{i}'][None] for i in [1,2]}}
        gen = torch.Generator().manual_seed(seed + item['ep']*10000 + item['frame'])
        item['noise'] = torch.randn(1,50,32,generator=gen)
    return stats
