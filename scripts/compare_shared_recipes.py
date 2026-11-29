"""按相同 seed 比较两个实验 summary，不把未完成运行混进结果。"""
import argparse
import json
from pathlib import Path
from pfi.evaluation import paired_comparison


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--a',required=True,help='平均池化 summary.json')
    parser.add_argument('--b',required=True,help='注意力池化 summary.json')
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    result=paired_comparison(json.loads(Path(args.a).read_text()),json.loads(Path(args.b).read_text()))
    Path(args.out).write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
