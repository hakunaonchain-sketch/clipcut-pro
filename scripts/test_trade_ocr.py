import json,time,os,sys
os.environ['OMP_THREAD_LIMIT']='1'
sys.path.insert(0,'/workspace/clipcut-pro')
from tradeedit import ocr
S='/workspace/trading-edits/twitch-2954209354/work/v2/zI.mp4'
t=time.time()
V=ocr.Video(S); f=V.at(5); P=ocr.locate(f); print('locate',P,round(time.time()-t,1),flush=True)
raw=ocr.read_frame(f,P); print(raw, round(time.time()-t,1),flush=True)
P,recs=ocr.scan(S,0,21,0.25)
ev,recs=ocr.events(recs)
print('scan',round(time.time()-t,1))
print(json.dumps({k:(v['t'],v['text']) for k,v in ev.items()}))
print('coin',ocr.coin_name(S,P,5))
for r in recs[::4]: print(r['t'], r.get('consistent'), {k:(r.get(k) or {}).get('text') for k in ocr.LABELS})
json.dump({'ev':ev,'recs':[{k:v for k,v in r.items() if k!='raw'} for r in recs]},open('/workspace/tradebot-dev/onboard_ocr.json','w'),default=str)
