"""Convert a selected, signed connection table into a normalized controller graph."""
import argparse
import csv
import math
from collections import defaultdict

def convert(rows, inputs, outputs):
    totals = defaultdict(float)
    edges = defaultdict(float)
    for row in rows:
        s, t = row['pre_root_id'].strip(), row['post_root_id'].strip()
        weight = float(row['syn_count']) * int(row['sign'])
        if not math.isfinite(weight) or abs(int(row['sign'])) != 1 or float(row['syn_count']) <= 0:
            raise ValueError('Use a positive synapse count and sign 1 or -1')
        edges[s,t] += weight
        totals[t] += abs(weight)
    if any(v not in {s for s,t in edges} for v in inputs) or any(v not in totals for v in outputs):
        raise ValueError('Check input/output IDs against the selected subgraph')
    for (s,t), w in edges.items():
        yield 'n'+s,'n'+t,w/totals[t]
    for name, node in zip(('clear','near','closing','biasL','biasR'), inputs):
        yield name,'n'+node,1.5
    for name, node in zip(('go','left','right'),outputs):
        yield 'n'+node,name,1.5

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file')
    p.add_argument('--inputs',nargs=5,required=True)
    p.add_argument('--outputs',nargs=3,required=True)
    a = p.parse_args()
    with open(a.file,newline='') as f:
        result = list(convert(csv.DictReader(f),a.inputs,a.outputs))
    with open('custom.csv','x',newline='') as f:
        w = csv.writer(f)
        w.writerow(['source','target','weight'])
        w.writerows(result)
