"""Validate this TF 1.15 uncompressed TensorBundle and inspect its saved input graph."""
import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / 'weights'


def varint(data, offset):
    value = 0
    for shift in range(0, 70, 7):
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7f) << shift
        if byte < 0x80:
            return value, offset
    raise ValueError('Malformed varint')


def fields(data):
    result = {}
    pos = 0
    while pos < len(data):
        tag, pos = varint(data, pos)
        kind = tag & 7
        if kind == 0:
            value, pos = varint(data, pos)
        else:
            if kind == 2:
                size, pos = varint(data, pos)
            else:
                size = {1: 8, 5: 4}[kind]
            value = data[pos:pos + size]
            pos += size
            if kind != 2:
                value = int.from_bytes(value, 'little')
        result.setdefault(tag >> 3, []).append(value)
    return result


def shape(data):
    return [struct.unpack('q', struct.pack('Q', fields(d)[1][0]))[0] for d in fields(data).get(2, [])]


def graph_contract(data):
    meta = fields(data)
    info = fields(meta[1][0])
    inputs = {}
    ops = 0
    for raw_node in fields(meta[2][0])[1]:
        n = fields(raw_node)
        ops += 1
        if n[2][0] in (b'Placeholder', b'PlaceholderWithDefault'):
            attrs = {a[1][0]: fields(a[2][0]) for a in map(fields, n.get(5, []))}
            inputs[n[1][0].decode()] = shape(attrs[b'shape'][7][0]) if b'shape' in attrs else None
    return dict(tensorflow=info[5][0].decode(), nodes=ops, placeholders=inputs)


def masked_crc32c(data):
    crc = 0xffffffff
    for byte in data:
        crc = CRC_TABLE[(crc ^ byte) & 255] ^ (crc >> 8)
    crc ^= 0xffffffff
    return (((crc >> 15) | (crc << 17)) + 0xa282ead8) & 0xffffffff


def make_crc_table():
    result = []
    for byte in range(256):
        x = byte
        for _ in range(8):
            x = (x >> 1) ^ (0x82f63b78 if x & 1 else 0)
        result.append(x)
    return result


CRC_TABLE = make_crc_table()


def entries(table, start, length):
    block = table[start:start + length]
    compression = table[start + length]
    if compression != 0 or masked_crc32c(block + bytes([compression])) != struct.unpack_from('<I', table, start + length + 1)[0]:
        raise ValueError('Unsupported or damaged table block')
    restarts = struct.unpack_from('<I', block, length - 4)[0]
    limit = length - 4 * (restarts + 1)
    pos, key = 0, b''
    while pos < limit:
        prefix, pos = varint(block, pos)
        suffix, pos = varint(block, pos)
        size, pos = varint(block, pos)
        key = key[:prefix] + block[pos:pos + suffix]
        pos += suffix
        yield key, block[pos:pos + size]
        pos += size
    if pos != limit:
        raise ValueError('Invalid block length')


def bundle_tensors(table, payload):
    if table[-8:].hex() != '57fb808b247547db':
        raise ValueError('Bad TensorBundle table footer')
    footer, pos = table[-48:], 0
    handles = []
    for _ in range(4):
        val, pos = varint(footer, pos)
        handles.append(val)
    tensors = {}
    for _, handle in entries(table, handles[2], handles[3]):
        start, pos = varint(handle, 0)
        length, _ = varint(handle, pos)
        for key, value in entries(table, start, length):
            if not key:
                continue
            meta = fields(value)
            start = meta.get(4, [0])[0]
            size = meta[5][0]
            data = payload[start:start + size]
            if len(data) != size or masked_crc32c(data) != meta[6][0]:
                raise ValueError(f'Failed tensor checksum: {key!r}')
            tensors[key.decode()] = {'shape': shape(meta[2][0]), 'bytes': size}
    return tensors


def main():
    bundle = bundle_tensors((WEIGHTS/'best_model.index').read_bytes(), (WEIGHTS/'best_model.data-00000-of-00001').read_bytes())
    graph = graph_contract((WEIGHTS/'best_model.meta').read_bytes())
    report = dict(graph=graph, verified_tensor_count=len(bundle), tensors=bundle)
    (HERE / 'checkpoint.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(graph['tensorflow'], 'nodes:', graph['nodes'], 'verified tensor payloads:', len(bundle))


if __name__ == '__main__':
    main()
