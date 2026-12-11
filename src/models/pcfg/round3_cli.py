"""Train raw BPE or generate one of the two fixed round3 PCFGs."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import round3_model as r3

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('action',choices=('train','generate'))
parser.add_argument('--source',choices=('rockyou','000webhost'),required=True)
parser.add_argument('--method',choices=r3.METHODS,default=r3.INTERP)
parser.add_argument('--limit',type=int,default=100000000)
parser.add_argument('--runtime')
parser.add_argument('--control',choices=('baseline','leet'))
args=parser.parse_args()
if args.action=='train':print(json.dumps(r3.train_chunk(args.source)),flush=True)
else:
    if not 1<=args.limit<=100000000 or not args.runtime:parser.error('generate requires --runtime and 1..100M limit')
    if args.control and args.method!=r3.INTERP:parser.error('Endpoint controls apply only to interpolation')
    r3.generate(args.source,args.method,args.limit,args.runtime,args.control)
