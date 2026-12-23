"""One user-facing local research entry with coverage details and optional long alignment.
Reuse passage.assess and the original CLI commands. No outputs outside the private research directory.
"""
import argparse,sys,json,wave
import passage
from passage import HERE,local,read_text,read_back,replay,identity,digest
from scope41 import export,scope
LOCK='c802b37efd13119130cb4a6a7b86e1ef7922d53f6410e408393aa8597fbaba92'
def check():
    from reading42 import signature
    from run_chain import deployment
    plan=HERE/'passage34/protocol40.json'
    if digest(plan)!=LOCK:raise ValueError('baseline_protocol_changed')
    cfg=json.loads(plan.read_text('utf8'))
    if not all(digest(HERE/f)==v for f,v in (cfg['program']|cfg['config']['versions']).items()):
        raise ValueError('baseline_source_changed')
    if deployment(HERE/'runtime9')!=cfg['config']['runtime9']:raise ValueError('acoustic_deployment_changed')
    return dict(standard=cfg['model'],standard_sha=cfg['version'],
          long_sha=identity(json.dumps(signature(),sort_keys=True)),client_sha=digest(HERE/'passage42.py'),
          coverage_sha=digest(HERE/'scope41.py'))
def main():
    if sys.argv[1:2] in (['compare'],['replay']):return passage.main()
    cli=argparse.ArgumentParser(description='本地英语整篇评测及证据范围。长序列使用分块回溯。')
    commands=cli.add_subparsers(dest='command',required=True)
    commands.add_parser('verify')
    p=commands.add_parser('assess')
    p.add_argument('--wav',required=True);p.add_argument('--text-file',required=True)
    p.add_argument('--version');p.add_argument('--repeat-of')
    p.add_argument('--device',choices=('cuda','cpu'));p.add_argument('--replay',nargs='+',default=[])
    p=commands.add_parser('coverage');p.add_argument('--receipt',required=True)
    commands.add_parser('replay',add_help=False);commands.add_parser('compare',add_help=False)
    args=cli.parse_args()
    if args.command=='coverage':
        path=local(args.receipt);s=scope(read_back(path)['measurement'])
        print(json.dumps(dict(report=str(export(path)),scope_warnings=s['warnings'],whole_score=None),ensure_ascii=False))
        return
    from reading42 import Reader,ARTICLE
    from article_engine34 import torch,verify,verify_asr,VERSION
    from article_signal34 import praat
    current=check()
    if args.command=='verify':
        result=current|dict(long_version=ARTICLE,acoustic_model=VERSION,verified=verify(),reference_assets=verify_asr(),
          pitch=praat().__version__,device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',whole_score_enabled=False)
    else:
        prev=read_back(local(args.repeat_of)) if args.repeat_of else None
        wav=local(args.wav);txt=read_text(args.text_file)
        if prev and (identity(txt)!=prev['text_sha256'] or (args.version and args.version!=prev['article_version'])):
            raise ValueError('cannot_link_different_reference')
        engine=Reader(args.device)
        result=passage.assess(engine,wav,txt,args.version,prev)
        path=result['receipt'];m=read_back(path)['measurement'];s=scope(m)
        q=m.get('phonetic_coverage',{})
        result.update(coverage_report=str(export(path)),scope_warnings=s['warnings'],model=m['model'],
            phone_status=q.get('status'),long_alignment=m.get('long_alignment'),verification=current,
            clips=[],clips_unavailable=[])
        for key in args.replay:
            try:result['clips'].append(str(replay(path,wav,key)))
            except ValueError as err:result['clips_unavailable'].append([key,str(err)])
        if engine.device=='cuda':result['peak_torch_MiB']=round(torch.cuda.max_memory_allocated()/2**20,1)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=='__main__':
    try:main()
    except (ValueError,FileNotFoundError,PermissionError,UnicodeError,wave.Error,IsADirectoryError) as e:
        print(json.dumps(dict(error=str(e),official_score=None,whole_score=None),ensure_ascii=False),file=sys.stderr)
        sys.exit(2)
