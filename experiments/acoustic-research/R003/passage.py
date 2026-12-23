"""Offline SpeakAI passage research entry. Only the research directory is written."""
from pathlib import Path
from passage_records import snapshot,read_back,store,comparison,pcm_id,replay,identity,digest,RUNS
import argparse,sys,json,os,wave
HERE=Path(__file__).resolve().parent
def local(path):
    if not path:return None
    p=Path(path)
    if str(p).startswith(('\\\\','//')):raise ValueError('local_files_only')
    p=p.resolve(strict=True)
    if not p.is_file() or str(p).startswith(('\\\\','//')):raise ValueError('local_files_only')
    return p
def file_limit(p,max_n):
    if p.stat().st_size>max_n:raise ValueError('input_too_large')
def read_text(path):
    p=local(path);file_limit(p,480000)
    return p.read_bytes().decode('utf-8-sig')
def assess(engine,wav,text,version=None,prior=None):
    from run_chain import deployment
    from lab34 import validate
    wav=local(wav)
    file_limit(wav,500*1024*1024)
    if prior and version is None:version=prior['article_version']
    before=digest(wav)
    z=engine.read(wav,text)
    if z['wave_sha256']!=before:raise ValueError('recording_changed')
    if z.get('pause_measurement_version')!=digest(HERE/'pauses35.py'):raise ValueError('pause_model_changed')
    z['pcm_sha256']=pcm_id(wav)
    if digest(wav)!=before:raise ValueError('recording_changed')
    z['acoustic_deployment']=deployment(HERE/'runtime9')
    validate(z)
    r=snapshot(z,text,version,prior)
    r['reader_sha256']=digest(Path(__file__))
    r['report_sha256']=digest(HERE/'passage_records.py')
    path=store(r)
    data=z.get('overview',{})
    return dict(receipt=str(path),report=str(path.with_name('回听记录.md')),
        state=z['state'],reason=z['reason'],official_score=None,whole_score=None,
        recording_id=r['recording_id'],first_recording_id=r['first_recording_id'],
        sentences=data.get('located_sentences'),reference_words=data.get('reference_words'),
        acoustic_words=data.get('acoustic_words'),events=data.get('events'),line_cleaning=z.get('interference_check',{}).get('applied',False),
        review_only_sentences=[1+i for i in z.get('review_only_sentences',[])],speech_breaks=data.get('speech_breaks'),independent_skip_cues=z.get('independent_skip_cues',[]),duration=z.get('audio',{}).get('seconds'),
        processing=z.get('elapsed_seconds'),device=z['device'],pause_adjustments=z.get('pause_adjustments'),comparison=r.get('comparison_to_previous'))
def main():
    cli=argparse.ArgumentParser(description='本机整篇朗读研究评测。输出到本地研究目录。')
    act=cli.add_subparsers(dest='command',required=True)
    act.add_parser('verify',help='校验离线资源')
    p=act.add_parser('assess',help='评测一篇新的录音并保留回听记录')
    p.add_argument('--wav',required=True)
    p.add_argument('--text-file',required=True)
    p.add_argument('--version',default=None)
    p.add_argument('--repeat-of')
    p.add_argument('--device',choices=['cpu','cuda'])
    p.add_argument('--replay',nargs='+',default=[])
    p=act.add_parser('replay',help='根据记录和原始录音生成回听片段')
    p.add_argument('--receipt',required=True)
    p.add_argument('--wav',required=True)
    p.add_argument('--clip',required=True,nargs='+')
    c=act.add_parser('compare',help='检查两轮朗读的可比范围')
    c.add_argument('previous')
    c.add_argument('current')
    args=cli.parse_args()
    if args.command=='compare':
        result=comparison(read_back(local(args.previous)),read_back(local(args.current)))
    elif args.command=='replay':
        result=dict(clips=[str(replay(local(args.receipt),local(args.wav),s)) for s in args.clip])
    else:
        from article_engine34 import torch,VERSION,verify,verify_asr
        from reading40 import Reader,ARTICLE,signature
        from run_chain import deployment
        from article_signal34 import praat
        actual=deployment(HERE/'runtime9')
        if actual!='2210b0ca9bb533bd8782f5710c0da05fd8703ab52fea3a2d1776c7e5f0b2efbf':
            raise ValueError('acoustic_release_changed')
        if args.command=='verify':
            result=dict(version=ARTICLE,acoustic_model=VERSION,verified=verify(),reference_assets=verify_asr(),
               pitch=praat().__version__,cuda=torch.cuda.is_available(),device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
               source_sha256=identity(json.dumps(signature(),sort_keys=True)),pause_measurement_version=digest(HERE/'pauses35.py'),
               whole_score_enabled=False)
        else:
            prev=read_back(local(args.repeat_of)) if args.repeat_of else None
            wav=local(args.wav)
            text=read_text(args.text_file)
            if prev and (identity(text)!=prev['text_sha256'] or args.version and args.version!=prev['article_version']):
                raise ValueError('cannot_link_different_reference')
            engine=Reader(args.device)
            result=assess(engine,wav,text,args.version,prev)
            if args.replay:
                result['clips']=[];result['clips_unavailable']=[]
                for k in args.replay:
                    try:result['clips'].append(str(replay(result['receipt'],wav,k)))
                    except ValueError as e:result['clips_unavailable'].append([k,str(e)])
            if engine.device=='cuda':result['peak_torch_MiB']=round(torch.cuda.max_memory_allocated()/2**20)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=='__main__':
    try:main()
    except (ValueError,FileNotFoundError,PermissionError,UnicodeError,wave.Error,IsADirectoryError) as e:
        print(json.dumps(dict(error=str(e),official_score=None),ensure_ascii=False),file=sys.stderr)
        sys.exit(2)
