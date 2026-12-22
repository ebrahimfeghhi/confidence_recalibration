"""Run on Naboo to enumerate checksum-receipted old PyTorch seed trunks."""
import json
import re
from pathlib import Path

base=Path.home()/'alderaan_backups';out={}
for directory,receipts in [('2026-12-09-seed-trunks','metadata/receipts'),('2026-12-20-retained-old-seed-trunks','receipts')]:
    root=base/directory
    for path in (root/receipts).glob('*.json'):
        data=json.loads(path.read_text());code=data.get('complex',path.stem)
        archive=root/'data'/data.get('archive',code+'.tar.shuffle.zst')
        if not archive.is_file():continue
        for item in data.get('files',[]):
            name=item['name'];match=re.fullmatch(r'free_(\d+)\.npz',name)
            if match:out[f'{code}:{match[1]}']=dict(archive=str(archive),member=name,sha256=item.get('sha256'),size=item.get('size'))
print(json.dumps(out,indent=2))
