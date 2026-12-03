from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parents[1]
rows=json.loads((root/'provenance/original_files.json').read_text())
for r in rows:
 p=root/r['proposed_release_path']
 assert p.is_file() and p.stat().st_size==r['size_bytes'],p
 assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],p
print(f'All {len(rows)} source-derived files match public-release SHA256 values; '+str(sum(r['byte_identical_to_local_original'] for r in rows))+' are byte-identical to local originals.')
