from pathlib import Path
import argparse
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description='DeepSeek bottleneck logging')
    p.add_argument('action',choices=['on','off','status'])
    p.add_argument('--data-dir',type=Path,default=ROOT/'connection-data')
    a=p.parse_args();flag=a.data_dir/'profile-bottlenecks.flag'
    if a.action=='on':flag.parent.mkdir(parents=True,exist_ok=True);flag.touch()
    elif a.action=='off':flag.unlink(missing_ok=True)
    print('Diagnostic logging: '+('ON' if flag.exists() else 'OFF'))
    print('Updated running engines notice changes within about one second.')
    print('Logs: '+str(a.data_dir/'bottleneck-front.jsonl')+' / bottleneck-back.jsonl')
if __name__=='__main__':main()
