"""Generate or inspect the synthetic E32 obstruction case. Python 3, standard library only."""
import argparse
import csv
import hashlib
import math
import struct
from pathlib import Path

N = 32
X, Z, Y = N + 4, N, 4*N
H, C = .0005, 60.

def index(x, z, y):
    return x + X*(z + Z*y)

def geometry():
    mask = bytearray(X*Z*Y)
    for y in range(Y):
        for z in range(Z):
            if 48 <= y < 64 and z < 16:
                continue
            start = index(0, z, y)
            mask[start:start+N] = bytes([2 if y < N else 1])*N
    # The specialised driver requires these tags. These isolated singletons
    # cannot exchange populations with the channel. Exclude from physics.
    for i, tag in enumerate([3,4,5,6,7,8,9,10,12,13,15,16]):
        mask[index(N+2, 1, 2*i)] = tag
    return mask

def inspect(mask):
    if Path('mask.bin').read_bytes() != mask:
        raise ValueError('Not the E32 mask')
    raw = Path('last.bin').read_bytes()
    if len(raw) != len(mask)*16:
        raise ValueError('Wrong field length')
    with open('history.csv') as f:
        rows = list(csv.DictReader(f))
    if int(rows[-1]['step']) != 14400 or any(not math.isfinite(float(v)) for r in rows for v in r.values()):
        raise ValueError('Incomplete or nonfinite history')
    def plane(y):
        vals = [struct.unpack_from('<4f', raw, 16*index(x,z,y)) for x in range(N) for z in range(N)]
        q = sum(v[0] for v in vals)*C*H*H*1000
        p = sum(v[3] for v in vals)*1.2*C*C/(3*N*N)
        return q, p
    def face(y, k):
        return (plane(y-1)[k]+plane(y)[k])/2
    print('Outlet section (L/s):', face(120,0))
    print('Pressure drop (Pa):', face(40,1)-face(120,1))
    print('Field SHA-256:', hashlib.sha256(raw).hexdigest())

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['make','inspect'])
    args = parser.parse_args()
    if args.action == 'make':
        with open('mask.bin','xb') as f:
            f.write(geometry())
    else:
        inspect(geometry())
