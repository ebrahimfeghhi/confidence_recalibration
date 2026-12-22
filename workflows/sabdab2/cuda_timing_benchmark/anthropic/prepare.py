"""Freeze the CUDA timing cohort as local, MSA-equipped Protenix JSON jobs."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def prepare(native_dir, output):
    native_manifest = native_dir/'manifest.json'
    source = json.loads(native_manifest.read_text())
    assert digest(native_manifest) == (native_dir/'manifest.sha256').read_text().strip()
    assert len(source['selected']) == 18 and source['samples'] == 30 and source['passes'] == 2
    pins = json.loads((output/'upstream/protenix_v2/stock/PINS.json').read_text())
    selected = []
    for item in source['selected']:
        original = Path(item['job'])
        assert digest(original) == item['job_sha256']
        jobs = json.loads(original.read_text())
        assert len(jobs) == 1 and jobs[0]['name'] == item['input_id']
        msa_hashes = {}
        tokens = 0
        for entry in jobs[0]['sequences']:
            assert set(entry) == {'proteinChain'}
            chain = entry['proteinChain']
            tokens += int(chain['count']) * len(chain['sequence'])
            for key in ('pairedMsaPath', 'unpairedMsaPath'):
                msa = Path(chain[key]).resolve(strict=True)
                assert msa.is_file() and msa.stat().st_size > 0
                chain[key] = str(msa)
                if str(msa) not in msa_hashes:
                    msa_hashes[str(msa)] = digest(msa)
        assert tokens == item['actual_tokens']
        destination = output/'inputs'/f"{item['input_id']}.json"
        destination.parent.mkdir(exist_ok=True)
        destination.write_text(json.dumps(jobs, indent=2)+'\n')
        selected.append({
            'input_id': item['input_id'], 'target_tokens': item['target_tokens'],
            'actual_tokens': tokens, 'replicate': item['replicate'], 'seed': item['seed'],
            'job': str(destination), 'job_sha256': digest(destination),
            'original_job_sha256': item['job_sha256'], 'msa_sha256': msa_hashes,
            'native_features_sha256': item['features_sha256'],
        })
    manifest = {
        'native_manifest_sha256': digest(native_manifest),
        'native_weights_sha256': source['weights_sha256'],
        'native_binary_sha256': source['binary_sha256'],
        'official_checkpoint_sha256': pins['checkpoint']['sha256'],
        'official_wheel_sha256': pins['wheel']['sha256'],
        'cycles': 2, 'pose_counts': [5, 10, 15, 20, 25, 30], 'steps': 20, 'selected': selected,
    }
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'Prepared {len(selected)} inputs with validated original MSA files.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native_dir', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    prepare(args.native_dir.resolve(), args.output.resolve())
