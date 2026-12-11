"""Verify the official course ZIP and materialize RGB-only, shared Part1/2 inputs."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ROOT/'data/Project4.zip')
    parser.add_argument('--output', type=Path, default=ROOT/'data/part12_20261103')
    parser.add_argument('--max-side', type=int, default=1024)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print('PLAN ONLY: official course ZIP, original midpoint split, RGB only, max side', args.max_side)
        return
    from PIL import Image
    if args.max_side < 64:
        raise ValueError('Invalid resolution')
    specs = json.loads((ROOT/'configs/sources.json').read_text())['course_data']
    archive = args.archive.resolve()
    if not archive.is_file():
        parser.error(f'Course ZIP not found: {archive}. Obtain it from the course and pass --archive.')
    if digest(archive) != specs['sha256']:
        raise ValueError('Archive SHA256 mismatch')
    raw = ROOT/'data/part12_raw_20261103'
    with zipfile.ZipFile(archive) as zf:
        members = zf.infolist()
        for member in members:
            p = PurePosixPath(member.filename)
            if p.is_absolute() or '..' in p.parts or '\\' in member.filename or ':' in member.filename:
                raise ValueError('Unsafe archive path')
            if ((member.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError('Archive symlinks are not supported')
        for member in members:
            target = raw/member.filename
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            data = zf.read(member)
            if target.exists():
                if target.read_bytes() != data:
                    raise ValueError(f'Existing raw file differs: {member.filename}')
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
    args.output.mkdir(parents=True, exist_ok=False)
    records = {}
    for scene in ['waymo-405841', 'dl3dv-2', 're10k-1']:
        split_file = ROOT/'configs/splits'/f'{scene}.json'
        split = json.loads(split_file.read_text())
        dense, sparse, test = map(set, [split['dense_train'],split['sparse_train'],split['test']])
        if dense & test or not sparse <= dense or len(dense) != len(split['dense_train']):
            raise ValueError('Invalid original split')
        source = raw/Path(split['image_dir']).relative_to('data/raw')
        actual = {p.name for p in source.iterdir() if p.suffix.lower() in ['.png','.jpg','.jpeg']}
        if actual != dense | test:
            raise ValueError(f'Incomplete course data: {scene}')
        records[scene] = {'dense':len(dense),'sparse':len(sparse),'test':len(test)}
        for setting in ['dense','sparse']:
            dest = args.output/scene/setting
            (dest/'images').mkdir(parents=True)
            files = []
            for name in split[f'{setting}_train']:
                if setting == 'sparse':
                    # Reuse identical prepared RGB bytes, not cameras or geometry.
                    src = args.output/scene/'dense/images'/name
                    import os
                    os.link(src, dest/'images'/name)
                    continue
                with Image.open(source/name) as image:
                    image = image.convert('RGB')
                    scale = min(1., args.max_side/max(image.size))
                    size = tuple(max(1, round(v*scale)) for v in image.size)
                    image = image.resize(size, Image.Resampling.LANCZOS)
                    image.save(dest/'images'/name)
                files.append({'name':name,'raw_sha256':digest(source/name),'input_sha256':digest(dest/'images'/name),'size':size})
            (dest/'manifest.json').write_text(json.dumps({'scene':scene,'setting':setting,'split_sha256':digest(split_file),'train_images':split[f'{setting}_train'],'test_images':split['test'],'max_side':args.max_side,'ground_truth_used_for_initialization':False,'files':files},indent=2))
        print(scene, records[scene], flush=True)
    (args.output/'ready.json').write_text(json.dumps({'status':'ready','raw_root':str(raw),'archive_sha256':digest(archive),'max_side':args.max_side,'counts':records},indent=2))
    print('PART12_DATA_READY', flush=True)

if __name__ == '__main__':
    main()
