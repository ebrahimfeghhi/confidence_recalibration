"""Stage a separate, pinned GPU-capable environment without using a GPU."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
from urllib.request import urlopen
from urllib.parse import unquote
import zipfile

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

ROOT = Path.home() / 'bioemu2-issue24'
MAX = 18_000_000_000
WHEELS = ROOT / 'cuda-wheels'
ENV = ROOT / 'cuda-env'


def allocation():
    return int(subprocess.check_output(['du', '-sB1', str(ROOT)]).split()[0])


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    WHEELS.mkdir(exist_ok=True)
    lock = tomllib.loads((ROOT / 'source/uv.lock').read_text())['package']
    tags = {tag: i for i, tag in enumerate(sys_tags())}
    names = set('torch cuda-bindings cuda-pathfinder cuda-toolkit cuequivariance cuequivariance-torch cuequivariance-ops-cu13 cuequivariance-ops-torch-cu13 opt-einsum platformdirs nvidia-ml-py'.split())
    names.update(p['name'] for p in lock if p['name'].startswith('nvidia-') and not p['name'].endswith('cu12'))
    packages = []
    for name in sorted(names):
        options = [p for p in lock if p['name'] == name and (name != 'torch' or p['version'] == '2.13.0') and (name not in {'cuda-bindings', 'cuda-toolkit'} or p['version'].startswith('13.'))]
        assert len(options) == 1, (name, [p['version'] for p in options])
        package = options[0]
        matches = []
        for entry in package.get('wheels', []):
            filename = unquote(entry['url'].split('/')[-1])
            _, _, _, wheel_tags = parse_wheel_filename(filename)
            valid = wheel_tags & tags.keys()
            if valid:
                matches.append((min(tags[t] for t in valid), filename, entry))
        assert matches, name
        _, filename, entry = min(matches, key=lambda choice: choice[0])
        packages.append(dict(name=name, version=package['version'], filename=filename, **entry))
    print(f'Staging {len(packages)} CUDA wheels, total {sum(p["size"] for p in packages)/1e9:.2f} GB', flush=True)
    for p in packages:
        path = WHEELS / p['filename']
        expected_hash = p['hash'].split(':')[1]
        if not path.exists():
            if allocation() + p['size'] >= MAX:
                raise RuntimeError('Download would exceed disk envelope')
            # Prefer public PyPI's identical locked artifact; fall back to the pinned upstream artifact.
            with urlopen(f"https://pypi.org/pypi/{p['name']}/{p['version']}/json", timeout=30) as response:
                meta = json.load(response)
            urls = [d['url'] for d in meta['urls'] if d['digests']['sha256'] == expected_hash]
            url = urls[0] if urls else p['url']
            temporary = path.with_suffix('.part')
            subprocess.run(['curl', '-fLsS', '--retry', '2', '--max-time', '300', url, '-o', str(temporary)], check=True)
            if temporary.stat().st_size != p['size'] or sha(temporary) != expected_hash:
                raise RuntimeError(f'Wheel size or digest mismatched: {p["name"]}')
            temporary.replace(path)
        assert sha(path) == expected_hash
        p['expanded_bytes'] = sum(i.file_size for i in zipfile.ZipFile(path).infolist())
        print(f"Verified {p['name']} {p['version']}: {p['size']/1e6:.1f} MB", flush=True)
    other_wheels = [p for p in (ROOT/'wheels').glob('*.whl') if not p.name.startswith('torch-') and parse_wheel_filename(p.name)[0] not in names]
    other_wheels.extend((ROOT/'local-wheels').glob('*.whl'))
    other_wheels = list({p.name: p for p in other_wheels}.values())
    all_wheels = other_wheels + [WHEELS/p['filename'] for p in packages]
    expanded = [sum(i.file_size for i in zipfile.ZipFile(p).infolist()) for p in all_wheels]
    bound = allocation() + sum(expanded) + max(expanded) + 300_000_000
    print(f'Conservative install bound {bound/1e9:.2f} GB', flush=True)
    (ROOT/'logs/cuda-wheel-plan.json').write_text(json.dumps({'wheel_artifacts':packages,'install_bound_bytes':bound,'cpu_reused_wheels':[{'filename':p.name,'sha256':sha(p)} for p in other_wheels]},indent=2))
    if bound >= MAX:
        raise RuntimeError('Conservative install bound exceeds envelope; folding remains active')
    subprocess.run([sys.executable, '-m', 'venv', str(ENV)], check=True)
    pip = [str(ENV/'bin/python'), '-m', 'pip']
    for p in all_wheels:
        subprocess.run([*pip, 'install', '--no-index', '--no-deps', '--no-compile', '--no-cache-dir', str(p)], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([*pip,'check'],check=True)
    subprocess.run([*pip,'freeze'],check=True,stdout=(ROOT/'logs/cuda-freeze.txt').open('w'))
    print(f'Allocated {allocation()/1e9:.3f} GB after install', flush=True)

if __name__ == '__main__':
    main()
