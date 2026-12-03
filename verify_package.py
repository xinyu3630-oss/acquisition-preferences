from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
lines=(root/'MANIFEST.sha256').read_text().splitlines()
for line in lines:
 digest,name=line.split('  ',1);p=root/name
 assert p.is_file(),name
 assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,name
print(f'All {len(lines)} package files match MANIFEST.sha256.')
