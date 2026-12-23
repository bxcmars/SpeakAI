"""SpeakAI local research only. An optional estimate never enters the original receipt or the application."""
from report44 import make_packet,show,validate,config,compact,code,FROZEN
from observe44 import observe,collect
from capture44 import Reader,STORE,digest,read,ensure
from passage import local,read_text,read_back,identity,replay
from passage42 import check
from decision43 import render,versions,write_once,LABEL
from pathlib import Path
import json,sys,time,wave,argparse,os
def serialize(z):return json.dumps(z,ensure_ascii=False,indent=2,allow_nan=False)
def save(recpath,rec,table,details=None,clips=None):
    p=Path(recpath).resolve()
    ensure(read_back(p)==rec,'recording_changed')
    package=make_packet(rec,table,digest(p))
    root=STORE/'estimates'/rec['recording_id']
    ensure(STORE.resolve() in root.resolve().parents and not root.is_symlink(),'invalid_output_path')
    root.mkdir(parents=True,exist_ok=True)
    tag=identity(serialize(package))[:16]
    data=root/('estimate-'+tag+'.json')
    write_once(data,serialize(package))
    ensure(validate(read(data))==package,'estimate_not_saved')
    links={'receipt':p,'result':data}
    if details:
        links.update(feedback=details['feedback'],coverage_report=details['coverage_report'])
    if clips:links.update({Path(c).stem:c for c in clips})
    relative={k:os.path.relpath(v,root).replace('\\','/') for k,v in links.items()}
    text=show(package,relative)
    out=root/('整篇估分-'+identity(text)[:16]+'.md')
    write_once(out,text)
    return dict(estimate_report=str(out),estimate_data=str(data),estimate_sha256=digest(data),
        estimate=compact(package),experimental_estimate=package['experimental_estimate'])
def run(wav,text,version=None,prior=None,device=None,tags=(),engine=None):
    start=time.perf_counter()
    config()
    if prior and (identity(text)!=prior['text_sha256'] or version and version!=prior['article_version']):
        raise ValueError('cannot_link_different_reference')
    out,rec,table=observe(wav,text,version,prior,device,engine)
    details=render(out['receipt'],wav);clips=[];failed=[]
    for name in dict.fromkeys(tags):
        try:clips.append(str(replay(out['receipt'],wav,name)))
        except ValueError as e:failed.append([name,str(e)])
    packet=save(out['receipt'],rec,table,details,clips)
    out.update(archived_report=out['report'],report=details['feedback'],coverage_report=details['coverage_report'],
         review=details,review_method=LABEL,review_code=versions(),clips=clips,clips_unavailable=failed,**packet)
    if out['reason']=='whole_reading_independent_validation_pending':out['reason']='local_evidence_no_official_article_grade'
    out.update(elapsed_with_feedback_seconds=round(time.perf_counter()-start,4),whole_score_enabled=False,
        independent_passage_acceptance='cancelled_by_user',switch_owner='user')
    return out
def existing(path,wav):
    from article_engine34 import verify
    from run_chain import deployment
    from passage import HERE
    from reading42 import signature,ARTICLE as extended
    from reading40 import signature as standard,ARTICLE as basic
    path=local(path);wav=local(wav);check();verify();config()
    rec=read_back(path);r=rec['measurement']
    expected={extended:signature,basic:standard}
    ensure(r.get('acoustic_deployment')==deployment(HERE/'runtime9') and r['model'] in expected
           and r.get('code')==expected[r['model']](),'incompatible_measurement')
    engine=Reader(r['device'])
    features,delta=engine.capture(wav,r)
    ensure(digest(wav)==r['wave_sha256'],'waveform_changed')
    return save(path,rec,features)|dict(receipt=str(path),original_device=engine.device,segment_max_difference=delta,
        official_score=None,whole_score=None,whole_score_enabled=False,switch_owner='user')
def main():
    if sys.argv[1:2] in (['compare'],['replay'],['coverage']):
        from passage43 import main as previous
        return previous()
    cli=argparse.ArgumentParser(description='本机研究估分。保留原始回执，应用成绩保持关闭。')
    a=cli.add_subparsers(dest='mode',required=True)
    a.add_parser('verify')
    p=a.add_parser('assess')
    p.add_argument('--wav',required=True);p.add_argument('--text-file',required=True)
    p.add_argument('--version');p.add_argument('--repeat-of');p.add_argument('--device',choices=['cuda','cpu'])
    p.add_argument('--replay',nargs='+',default=[])
    p=a.add_parser('estimate');p.add_argument('--receipt',required=True);p.add_argument('--wav',required=True)
    args=cli.parse_args()
    if args.mode=='verify':
        from article_engine34 import verify,verify_asr,torch
        from article_signal34 import praat
        result=check()|dict(verified=verify(),transcript=verify_asr(),pitch=praat().__version__,
            params_sha=FROZEN,software=code(),protocol=config()['version'],device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
            whole_score_enabled=False,official_score=None,whole_score=None,independent_passage_acceptance='cancelled_by_user',switch_owner='user')
    elif args.mode=='estimate':result=existing(args.receipt,args.wav)
    else:
        prior=read_back(local(args.repeat_of)) if args.repeat_of else None
        result=run(local(args.wav),read_text(args.text_file),args.version,prior,args.device,args.replay)
    print(serialize(result))
if __name__=='__main__':
    try:main()
    except (ValueError,FileNotFoundError,PermissionError,UnicodeError,wave.Error,IsADirectoryError) as e:
        print(serialize(dict(error=str(e),official_score=None,whole_score=None,experimental_estimate=None)),file=sys.stderr)
        sys.exit(2)
