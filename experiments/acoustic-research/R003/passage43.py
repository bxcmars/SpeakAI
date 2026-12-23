"""Current local research interface. Does not upload, publish grades or write to application storage."""
from passage import HERE,local,read_text,read_back,identity,replay
from passage42 import check
from decision43 import render,versions,LABEL
from capture43 import observe
from scope41 import scope
import argparse,sys,time,wave,json
def main():
    if sys.argv[1:2] in (['compare'],['replay'],['coverage']):
        from passage42 import main as classic
        return classic()
    cli=argparse.ArgumentParser(description='本机朗读测量与回听。保留版本与实际证据，不发布成绩。')
    actions=cli.add_subparsers(dest='command',required=True)
    actions.add_parser('verify')
    p=actions.add_parser('assess')
    p.add_argument('--wav',required=True);p.add_argument('--text-file',required=True)
    p.add_argument('--version');p.add_argument('--repeat-of')
    p.add_argument('--device',choices=('cpu','cuda'));p.add_argument('--replay',nargs='+',default=[])
    for action in ('coverage','replay','compare'):actions.add_parser(action,add_help=False)
    args=cli.parse_args()
    from reading42 import ARTICLE
    from article_engine34 import torch,verify,VERSION,verify_asr,digest
    from article_signal34 import praat
    if args.command=='verify':
        result=check()|dict(acoustic_model=VERSION,long_version=ARTICLE,verified=verify(),reference_assets=verify_asr(),
                    pitch=praat().__version__,device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
    else:
        tic=time.perf_counter()
        prev=read_back(local(args.repeat_of)) if args.repeat_of else None
        wav=local(args.wav);text=read_text(args.text_file)
        if prev and (identity(text)!=prev['text_sha256'] or (args.version and args.version!=prev['article_version'])):
            raise ValueError('cannot_link_different_reference')
        result=observe(args.device,wav,text,args.version,prev)
        path=result['receipt'];z=read_back(path)['measurement']
        info=render(path,wav)
        result.update(archived_report=result['report'],report=info['feedback'],coverage_report=info['coverage_report'],
                   model=z['model'],scope_warnings=scope(z)['warnings'],review=info,clips=[],clips_unavailable=[],
                   phone_status=z.get('phonetic_coverage',{}).get('status'),long_alignment=z.get('long_alignment'))
        if result['reason']=='whole_reading_independent_validation_pending':result['reason']='local_evidence_no_article_grade'
        for tag in args.replay:
            try:result['clips'].append(str(replay(path,wav,tag)))
            except ValueError as ex:result['clips_unavailable'].append([tag,str(ex)])
        result['elapsed_with_feedback_seconds']=round(time.perf_counter()-tic,4)
        if z['device']=='cuda':result['peak_torch_MiB']=round(torch.cuda.max_memory_allocated()/2**20,1)
    result.update(review_method=LABEL,review_code=versions(),entry_digest=digest(HERE/'passage43.py'),whole_score_enabled=False,
            independent_passage_acceptance='cancelled_by_user',switch_owner='user')
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=='__main__':
    try:main()
    except (ValueError,FileNotFoundError,PermissionError,UnicodeError,wave.Error,IsADirectoryError) as exc:
        print(json.dumps(dict(error=str(exc),official_score=None,whole_score=None),ensure_ascii=False),file=sys.stderr)
        sys.exit(2)

