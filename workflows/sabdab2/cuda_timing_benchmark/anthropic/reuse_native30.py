"""Import the identical verified 20-step, 30-pose CUDA measurements."""
import argparse
import json
from pathlib import Path
from prepare import digest, atomic


def reuse(root, native):
    manifest=json.loads((root/'manifest.json').read_text())
    assert digest(native/'manifest.json') == manifest['native_manifest_sha256']
    assert digest(native/'backend/cf-af3') == manifest['native_binary_sha256']
    assert digest(root.parent.parent/'cuda_weights/af3am-protenix2/protenix2.int8.bin.zst') == manifest['native_weights_sha256']
    for item in manifest['selected']:
        original_path=native/'results'/item['input_id']/'complete.json'
        original=json.loads(original_path.read_text())
        assert original['manifest_sha256'] == manifest['native_manifest_sha256'] and original['trunk_matched']
        assert original['actual_tokens'] == item['actual_tokens'] and original['target_tokens'] == item['target_tokens']
        prior=[row for row in original['timings'] if row['steps']==20 and row['poses']==30]
        assert len(prior)==1
        for filename, checksum in item['native_features_sha256'].items():
            assert digest(native/'inputs'/item['input_id']/'features'/filename) == checksum
        timing=prior[0]
        row=dict(timing)
        row.update(trunk_s=(timing['initial_trunk_ms']+timing['recycle_update_ms'])/1000,
                   sampler_s=timing['diffusion_ms']/1000,conf_s=timing['confidence_ms']/1000,
                   total_s=timing['native_total_with_capture_ms']/1000)
        row['compute_stage_sum_s']=row['trunk_s']+row['sampler_s']+row['conf_s']
        row.update(input_id=item['input_id'],actual_tokens=item['actual_tokens'],target_tokens=item['target_tokens'],
                   seed=item['seed'],cycles=2,backend='cuda',mode='fast',source='verified prior 30-pose CUDA benchmark',
                   wall_seconds=timing['wall_seconds_including_io'],group_size=1,group_wall_seconds=timing['wall_seconds_including_io'],
                   peak_process_mib_sampled=timing['peak_process_memory_mib_sampled'],
                   pair_sha256=original['trunk_pair']['first_sha256'],single_sha256=original['trunk_single']['first_sha256'],
                   manifest_sha256=digest(root/'manifest.json'),log=str(original_path.parent/'fold_20.log'),source_record_sha256=digest(original_path))
        path=root/'results/cuda/fast'/item['input_id']/'30'/'complete.json'
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():atomic(path,row)
    print('Reused 18 verified CUDA measurements at 30 poses.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('native',type=Path)
    args=parser.parse_args()
    reuse(args.root.resolve(),args.native.resolve())
