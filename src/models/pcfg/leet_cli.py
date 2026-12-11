"""Train/generate the isolated Leet variant; stdout contains candidates only."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import leet_model as leet

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('action',choices=('train','generate'))
parser.add_argument('--source',choices=('rockyou','000webhost'),required=True)
parser.add_argument('--limit',type=int,default=100_000_000)
parser.add_argument('--runtime')
parser.add_argument('--control',action='store_true')
args=parser.parse_args()
if args.action=='train':
    print(json.dumps(leet.train(args.source)),flush=True)
else:
    if not 1<=args.limit<=100_000_000 or not args.runtime:parser.error('generate needs --runtime and 1..100M limit')
    leet.generate(args.source,args.limit,args.runtime,args.control)
