"""Local two-panel listening. Calls no scoring model. All records stay under this folder."""
import sys,json,hashlib,re,datetime
from pathlib import Path
HERE=Path(__file__).resolve().parent
LOCK='097b404697b1c9197a85b61f49c730ee247a1dee7f8af6af6222409f3ac784d7'
CLIPS='cfe1c31cf0a057533c9fcd8a9880b1cd3e5fb0ffdf5e6ef7323206d94c3b281e'
FIELDS=('accuracy','fluency','prosody','recognizable')
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def inventory():
    f=HERE/'clips.json'
    if digest(f)!=CLIPS:raise ValueError('录音校验清单与冻结版不符')
    return json.loads(f.read_text('utf8'))
def distinct(first,second):
    if first.casefold()==second.casefold():raise ValueError('两组评分必须由两位不同的评审独立完成')
def assignment():
    p=HERE/'assignment.json'
    if digest(p)!=LOCK:raise ValueError('录音分组清单与冻结版不符')
    rows=json.loads(p.read_text('utf8'))['rows']
    assert len(rows)==len({q['key'] for q in rows})==160
    return rows
def order(panel):
    if panel not in ('A','B'):raise ValueError('请选择 A 或 B')
    rows=assignment()
    return sorted(rows,key=lambda r:hashlib.sha256((panel+'-'+r['key']).encode()).digest())
def wordcount(row):return len(re.findall("[A-Za-z]+(?:['’][A-Za-z]+)*",row['text']))
def check_inputs(row,values):
    if not isinstance(values,(tuple,list)) or len(values)!=4:raise ValueError('需要 4 个整数')
    if not all(type(v) is int and 0<=v<=limit for v,limit in zip(values,[10,10,10,wordcount(row)])):
        raise ValueError('评分或可辨词数越界')
    return dict(zip(FIELDS,values))
def overall(row,answer):
    a,f,p,n=[answer[k] for k in FIELDS]
    check_inputs(row,[a,f,p,n])
    return round(8*a*round(n/wordcount(row),2)+f+p,2)
def read_panel(panel):
    rows={z['key']:z for z in order(panel)}
    folder=HERE/('panel-'+panel)
    items={}
    if not folder.exists():return items
    for f in folder.glob('*.json'):
        z=json.loads(f.read_text('utf8'))
        k=z.get('key')
        if k not in rows or f.stem!=k or k in items:raise ValueError('记录编号错误')
        if z['panel']!=panel or z['audio']!=rows[k]['wav_sha256'] or z['lock']!=LOCK:raise ValueError('评分与录音不匹配')
        if z['independent'] is not True or not re.fullmatch('[a-zA-Z0-9_-]{3,32}',z['reviewer']):raise ValueError('缺少独立评分确认或评审代号')
        if 'exclude' in z:
            if z['exclude'] not in ('corrupt','interference','no_voice') or any(k in z for k in FIELDS):
                raise ValueError('排除记录不符合要求')
        else:overall(rows[k],z)
        items[k]=z
    if len({v['reviewer'] for v in items.values()})>1:raise ValueError('同一份表出现多位评审')
    return items
def play(wav):
    import winsound
    winsound.PlaySound(str(wav),winsound.SND_FILENAME|winsound.SND_NODEFAULT)
def review(panel):
    if (HERE/'已取消.md').is_file():print('本轮听评已取消。');return
    rows=order(panel)
    answers=read_panel(panel)
    print(f'本地独立听评 {panel}    已完成 {len(answers)} / {len(rows)}')
    if len(answers)==len(rows):return
    print('请先读当前文件夹的「听评说明.md」。本轮请独立判断，避免查看模型输出或与另一位评审讨论。')
    name=input('输入本人的匿名评审代号，3 至 32 个英文字母、数字或下划线。输入 Q 退出\\n> '.replace('\\n','\n')).strip()
    if name.upper()=='Q':return
    if not re.fullmatch('[a-zA-Z0-9_-]{3,32}',name):raise ValueError('代号格式不符')
    others=read_panel('B' if panel=='A' else 'A')
    if others:distinct(name,next(iter(others.values()))['reviewer'])
    if answers and next(iter(answers.values()))['reviewer']!=name:raise ValueError('此表已分配给另一位评审')
    if input('确认由本人独立听完每条并评分，请输入 YES 继续\\n> '.replace('\\n','\n')).strip()!='YES':return
    clips=inventory()
    dest=HERE/('panel-'+panel);dest.mkdir(exist_ok=True)
    for index,row in enumerate(rows,1):
        k=row['key']
        if k in answers:continue
        path=HERE/'clips'/(k+'.wav')
        if digest(path)!=clips[k]:raise ValueError('音频校验失败')
        print(f"\n{index} / {len(rows)}    {row['text']}    参考词数 {wordcount(row)}")
        play(path)
        while True:
            s=input('输入准确度、流利度、韵律、可辨词数，用空格隔开。回车重听，Q 保存进度并退出，X 标明无法评估\n> ').strip()
            if not s:play(path);continue
            if s.upper()=='Q':return
            if s.upper()=='X':
                why={'1':'corrupt','2':'interference','3':'no_voice'}.get(input('1 文件损坏   2 严重遮蔽   3 无人声   其他键返回\n> ').strip())
                if not why:continue
                values={'exclude':why}
            else:
                try:values=check_inputs(row,[int(i) for i in s.split()])
                except ValueError as ex:print(ex);continue
            if input('回车确认，其他键重填\n> '):continue
            result=dict(key=k,lock=LOCK,panel=panel,audio=row['wav_sha256'],reviewer=name,
                independent=True,recorded=datetime.datetime.now(datetime.timezone.utc).isoformat(),**values)
            with (dest/(k+'.json')).open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
            break
    print('本轮已完成，评分已保存在本机。')
if __name__=='__main__':
    if (HERE/'已取消.md').is_file():print('本轮听评已取消。');sys.exit(0)
    if len(sys.argv)==2 and sys.argv[1] in ('A','B'):review(sys.argv[1])
    else:
        for p in ['A','B']:print(p,len(read_panel(p)),len(order(p)))
