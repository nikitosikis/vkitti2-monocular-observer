"""Extract official archives locally, or fetch one camera via HTTP ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import re
import tarfile
import time
import urllib.error
import urllib.request

BASE = 'https://download.europe.naverlabs.com/virtual_kitti_2.0.3/'
ARCHIVES = {'rgb': 'rgb.tar', 'depth': 'depth.tar',
            'instancesegmentation': 'instanceSegmentation.tar', 'text': 'textgt.tar.gz'}
NAME = re.compile(r'(?:\./)?(Scene\d+/[^/]+)/frames/([^/]+)/(Camera_\d+)/[^/]+_(\d+)\.(?:jpg|png)\Z')
TEXT = {'intrinsic.txt', 'extrinsic.txt', 'pose.txt', 'bbox.txt', 'info.txt'}


def open_url(request, timeout=20):
    for attempt in range(4):
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except (urllib.error.URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(attempt+1)


def matches(name, scene, kind, camera, limit):
    path = PurePosixPath(name)
    if kind == 'text':
        return path.parent.as_posix() == scene and path.name in TEXT
    entry = NAME.fullmatch(name)
    return (entry is not None and image_key(entry) == (scene, kind, camera)
            and (limit is None or int(entry[4]) < limit))


def image_key(entry):
    return entry[1], entry[2].lower(), entry[3]


def save(root, name, data):
    path = root / PurePosixPath(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def local_extract(archive, root, scene, kind, camera, limit):
    count = 0
    with tarfile.open(archive, 'r:*') as source:
        for item in source:
            if item.isfile() and matches(item.name, scene, kind, camera, limit):
                with source.extractfile(item) as stream:
                    save(root, item.name, stream.read())
                count += 1
    return count


class RemoteTar:
    """Read blocks of an uncompressed TAR without downloading other views."""
    def __init__(self, url):
        self.url = url
        request = urllib.request.Request(url, headers={'Range': 'bytes=0-511'})
        with open_url(request) as reply:
            if reply.status != 206:
                raise OSError('Server did not honor byte ranges; use --archives.')
            self.size = int(reply.headers['Content-Range'].split('/')[1])
        self.start = 0
        self.data = b''

    def read(self, offset, length, prefetch=2**20):
        if length <= 0 or offset >= self.size:
            return b''
        if not (self.start <= offset and offset+length <= self.start+len(self.data)):
            end = min(self.size, offset+max(length, prefetch))-1
            request = urllib.request.Request(self.url, headers={'Range': f'bytes={offset}-{end}'})
            with open_url(request) as reply:
                if reply.status != 206 or not reply.headers['Content-Range'].startswith(f'bytes {offset}-{end}/'):
                    raise OSError(f'Unexpected range at {offset}; use --archives.')
                self.data = reply.read()
            self.start = offset
            if len(self.data) != end-offset+1:
                raise OSError(f'Truncated range at {offset}')
        start = offset-self.start
        return self.data[start:start+length]

    @staticmethod
    def header(block):
        if len(block) == 512 and block[257:262] == b'ustar':
            try:
                return tarfile.TarInfo.frombuf(block, 'utf-8', 'strict')
            except (tarfile.HeaderError, UnicodeError, ValueError):
                return None
        return None

    def next_image(self, offset):
        block_bytes = 512*2048
        while offset < self.size:
            data = self.read(offset, min(block_bytes, self.size-offset))
            for delta in range(0, len(data), 512):
                item = self.header(data[delta:delta+512])
                if item is not None and item.isfile() and NAME.fullmatch(item.name):
                    return offset+delta, item
            offset += len(data)
        return self.size, None

    def extract(self, root, scene, kind, camera, limit):
        wanted = (scene, kind, camera)
        # The official v2.0.3 archives group members lexically by
        # scene, variation and camera. Only use keys of validated images.
        low, high = 0, self.size
        while high-low > 512*2048:
            mid = ((low+high)//1024)*512
            offset, item = self.next_image(mid)
            if item is None or image_key(NAME.fullmatch(item.name)) >= wanted:
                high = mid
            else:
                low = min(high, offset+512+((item.size+511)//512)*512)
        offset, item = self.next_image(low)
        count = 0
        self.read(offset, 512, 12*2**20)
        while item is not None:
            entry = NAME.fullmatch(item.name)
            key = image_key(entry)
            if key > wanted or (key == wanted and limit is not None and int(entry[4]) >= limit):
                break
            if key == wanted:
                save(root, item.name, self.read(offset+512,item.size,12*2**20))
                count += 1
            following = offset+512+((item.size+511)//512)*512
            item = self.header(self.read(following, 512, 12*2**20))
            if item is None or not item.isfile() or not NAME.fullmatch(item.name):
                offset, item = self.next_image(following)
            else:
                offset = following
        return count


def prepare(root, archives, scene, camera, limit):
    def extract(kind):
        filename = 'vkitti_2.0.3_' + ARCHIVES[kind]
        archive = (archives or root) / filename
        existing = root / scene
        if kind == 'text' and all((existing/name).is_file() for name in TEXT):
            return
        if kind != 'text' and limit and any(
            all((directory/f'{prefix}_{i:05d}.{ext}').is_file() for i in range(limit))
            for directory in [existing/'frames'/folder/camera for folder in (kind, 'instanceSegmentation' if kind=='instancesegmentation' else kind)]
            for prefix, ext in [{'rgb': ('rgb','jpg'), 'depth': ('depth','png'), 'instancesegmentation': ('instancegt','png')}[kind]]
        ):
            return
        if kind == 'text' and not archive.exists() and archives is None:
            root.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(BASE+filename, archive)
        if archive.exists():
            count = local_extract(archive, root, scene, kind, camera, limit)
        elif archives is None:
            count = RemoteTar(BASE+filename).extract(root, scene, kind, camera, limit)
        else:
            raise FileNotFoundError(archive)
        minimum = 5 if kind == 'text' else (limit or 1)
        if count < minimum:
            raise ValueError(f'{scene} {camera} {kind}: {count} files, expected at least {minimum}. Use --archives if the server archive layout changed.')
        print(f'{scene} {camera} {kind}: {count} extracted', flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(extract, ARCHIVES))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data'))
    parser.add_argument('--archives', type=Path, help='directory with four official archives')
    parser.add_argument('--scenes', nargs='+', default=['Scene02'])
    parser.add_argument('--camera', choices=['Camera_0','Camera_1'], default='Camera_0')
    parser.add_argument('--limit', type=int, default=200, help='prefix frame count, 0 for full sequence')
    args = parser.parse_args()
    for scene in args.scenes:
        if scene not in {'Scene01','Scene02','Scene06','Scene18','Scene20'}:
            parser.error(f'Unknown scene {scene}')
        prepare(args.root, args.archives, f'{scene}/clone', args.camera, args.limit or None)


if __name__ == '__main__':
    main()
