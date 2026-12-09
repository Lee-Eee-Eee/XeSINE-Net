"""Build r3 paired-history forecast data without changing source simulation files."""
import json, hashlib, os
from pathlib import Path
from collections import Counter
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np

ROOT = Path('/home/researcher/rep900_database95_physical_r3')
OUT = Path('/home/researcher/rep900_training99_data')
SENSOR = Path('/home/researcher/rep900_agent_supervision/cuda_inputs98/graph.npz')
N = 4553

def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def indexes(time, targets):
    out=[]
    for t in targets:
        hits=np.flatnonzero(np.isclose(time,t,rtol=0,atol=1e-8))
        if not len(hits): raise ValueError(f'No exact native sample at {t}')
        out.append(hits[-1])
    return np.asarray(out)

def schedule_at(profile,t):
    clock=float(profile.get('time_origin_h',0)); result=None
    for s in profile['segments']:
        end=clock+float(s['hours'])
        if clock <= t+1e-9: result=float(s['fraction'])
        if clock-1e-9 <= t < end-1e-9: break
        clock=end
    if result is None: raise ValueError('no schedule value')
    return result

def interval_mean(profile,a,b):
    clock=float(profile.get('time_origin_h',0)); total=covered=0.
    for s in profile['segments']:
        end=clock+float(s['hours']); duration=max(0.,min(b,end)-max(a,clock))
        total+=duration*float(s['fraction']); covered+=duration; clock=end
    if abs(covered-(b-a))>1e-8: raise ValueError('operation interval not covered')
    return total/(b-a)

def main():
    manifest=json.loads((ROOT/'manifest.json').read_text()); cases=manifest['cases']
    if len(cases)!=256 or len({c['id'] for c in cases})!=256: raise ValueError('manifest count')
    receipt=json.loads((ROOT/'collection_status95.json').read_text())
    if receipt.get('complete_audited_trajectories')!=256: raise ValueError('not all cases audited')
    with np.load(SENSOR,allow_pickle=False) as g: sensor=g['response_matrix'].copy()
    if sensor.shape!=(9,N) or not np.allclose(sensor.sum(1),1): raise ValueError('sensor shape')
    # The old graph contributes only a fixed, geometric observation operator.
    keys=['ids','split','group','layout','history','history_time','history_truth','history_source','history_capture',
          'future_time','future_power','future_interval_power','future_truth','future_source','future_capture','current_truth']
    result={k:[] for k in keys}; equilibrium={}
    all_future_power=[]
    for n,c in enumerate(cases):
        with np.load(ROOT/'exports'/c['id']/'trajectory.npz',allow_pickle=False) as archive:
            a={k:archive[k] for k in ['time_h','ix','power','power_mw','cb_ppm','source','capture','lam']}
        profile=json.loads((ROOT/c['profile']).read_text()); anchor=float(c['anchor_h'])
        hist_t=np.asarray(c['observation_times_h']); fut_t=anchor+np.arange(1.,13.)
        hi=indexes(a['time_h'],hist_t); fi=indexes(a['time_h'],fut_t)
        if len(hi)!=17 or not np.isclose(hist_t[-1],anchor): raise ValueError(c['id'])
        power=N*a['power']/a['power'].sum(axis=1,keepdims=True)
        fields=np.concatenate((a['ix'],power[:,None,:]),axis=1)
        known=np.asarray([schedule_at(profile,t) for t in hist_t]); future=np.asarray([schedule_at(profile,t) for t in fut_t])
        fi_avg=np.asarray([interval_mean(profile,anchor+j,anchor+j+1) for j in range(12)])
        if not np.allclose(a['power_mw'][hi]/2750.,known,rtol=0,atol=2e-6): raise ValueError(f'{c["id"]} history operation mismatch')
        if not np.allclose(a['power_mw'][fi]/2750.,future,rtol=0,atol=2e-6): raise ValueError(f'{c["id"]} future operation mismatch')
        layout=int(c['loading'][1:]); obs=np.column_stack((power[hi]@sensor.T,a['cb_ppm'][hi],known))
        if layout not in equilibrium:
            if not np.isclose(a['time_h'][0],0): raise ValueError('initial snapshot missing')
            equilibrium[layout]={k:a[k][0].copy() for k in ['ix','source','capture']}
            equilibrium[layout]['q']=power[0].copy(); equilibrium[layout]['lam']=a['lam'].copy()
        else:
            for k in ['ix','source','capture']:
                if not np.allclose(equilibrium[layout][k],a[k][0],rtol=1e-5,atol=0): raise ValueError(f'{c["id"]} inconsistent initial equilibrium {k}')
        result['ids'].append(c['id']);result['split'].append(c['split']);result['group'].append(c['paired_group']); result['layout'].append(layout)
        result['history'].append(obs);result['history_time'].append(hist_t-anchor);result['history_truth'].append(fields[hi]);
        result['history_source'].append(a['source'][hi]);result['history_capture'].append(a['capture'][hi]);
        result['future_time'].append(fut_t-anchor);result['future_power'].append(future);result['future_interval_power'].append(fi_avg)
        result['future_truth'].append(fields[fi]);result['future_source'].append(a['source'][fi]);result['future_capture'].append(a['capture'][fi]);result['current_truth'].append(fields[hi[-1]])
        all_future_power.extend(future.tolist())
        if (n+1)%16==0: print(f'processed {n+1}/256',flush=True)
    for k in keys:
        result[k]=np.asarray(result[k])
        if result[k].dtype.kind=='f': result[k]=result[k].astype(np.float32)
    for field in ['ix','source','capture','q','lam']: result['eq_'+field if field!='lam' else 'lam']=np.stack([equilibrium[l][field] for l in range(4)])
    result['sensor_matrix']=sensor
    # Train, validation and test families are separated; held-out layout intentionally
    # shares operation families with train, testing transfer to a different loading.
    sets={s:set(result['group'][result['split']==s].tolist()) for s in np.unique(result['split'])}
    for held in ['validation','operation_test']:
        if held in sets and sets['train'] & sets[held]: raise ValueError(f'paired group leaked into {held}')
    OUT.mkdir(parents=True,exist_ok=True)
    target=OUT/'dataset.npz'; tmp=OUT/'dataset.tmp.npz'
    if target.exists(): raise FileExistsError(target)
    np.savez_compressed(tmp,**result); tmp.replace(target)
    info={'schema':'rep900-training99-v1','manifest_sha256':sha(ROOT/'manifest.json'),'source_model_id':manifest['physical_model_id'],
      'geometry_sensor_sha256':sha(SENSOR),'dataset_sha256':sha(target),'counts':dict(Counter(result['split'].tolist())),
      'shapes':{k:list(v.shape) for k,v in result.items()},'future_load_min':min(all_future_power),'future_load_max':max(all_future_power),
      'units':'I/X atoms/(barn cm); q=4553*zone kW / total kW; history signal is response_matrix*q; powers normalized 2750 MW',
      'future_sampling':'1-12h exact saved post-operation snapshots; no interpolation',
      'leakage':'no normalization fitted; history input excludes future labels; paired groups separated for train vs validation/operation test; L3 is held-out layout',
      'equilibrium':'Initial r3 state at t=0, checked same within loading for every case','observation_model':'synthetic nine regional power responses, not real detector signals'}
    (OUT/'manifest.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(info,indent=2),flush=True)
if __name__=='__main__': main()
