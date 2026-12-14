"""Verify all distributed files against the SHA-256 manifest."""
import hashlib
from pathlib import Path, PurePosixPath


def verify(root):
    seen = set()
    for line in (root / 'MANIFEST.sha256').read_text().splitlines():
        expected, name = line.split('  ', 1)
        relative = PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts or name in seen:
            raise SystemExit(f'Invalid or duplicate manifest path: {name}')
        if len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
            raise SystemExit(f'Invalid checksum: {name}')
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise SystemExit(f'Missing or unsafe file: {name}')
        if not path.resolve().is_relative_to(root.resolve()):
            raise SystemExit(f'Path escapes package: {name}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f'Checksum mismatch: {name}')
        seen.add(name)
    if not seen:
        raise SystemExit('Empty manifest')
    print(f'PASS: {len(seen)} distributed files match their SHA-256 checksums.')


if __name__ == '__main__':
    verify(Path(__file__).resolve().parents[1])
