#!/usr/bin/env python3
"""Read only obs metadata of public H5ADs via authenticated-free HTTP ranges.

The scientific source is the original scPerturb H5AD, not the balanced replay
cache. Full expression matrices are never requested. Local range cache is an
intermediate artifact and must not be distributed as a new dataset.
"""
from __future__ import annotations
import io, json, hashlib, csv, argparse, urllib.request, time, sys
from pathlib import Path
import numpy as np
import h5py

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SOURCE_MANIFEST = HERE/'upstream_sources.json'
if not SOURCE_MANIFEST.exists():
    SOURCE_MANIFEST = ROOT/'Data_S1/source_data/fixed_target/data_prep/upstream_sources.json'
SOURCES=json.loads(SOURCE_MANIFEST.read_text())['sources']
NAMES={'rpe1':'RPE1','k562':'K562_essential','jurkat_zenodo':'Jurkat','hepg2_zenodo':'HepG2'}

class RangeFile(io.RawIOBase):
    def __init__(self,url,size,cache,block=262144):
        self.url,self.size,self.pos,self.block=url,int(size),0,block
        self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True)
        self.bytes_fetched=0;self.calls=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=(offset if whence==0 else self.pos+offset if whence==1 else self.size+offset)
        if self.pos<0:raise ValueError('negative seek')
        return self.pos
    def _get(self,start):
        end=min(start+self.block,self.size)-1
        p=self.cache/f'{start:012d}-{end:012d}.bin'
        if p.exists():return p.read_bytes()
        req=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}'})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req,timeout=40) as resp:
                    expected=f'bytes {start}-{end}/{self.size}'
                    if resp.status!=206 or resp.headers.get('Content-Range')!=expected:
                        raise RuntimeError(f'Unexpected response {resp.status} {resp.headers.get("Content-Range")}')
                    data=resp.read(end-start+2)
                if len(data)!=end-start+1:raise RuntimeError('range size mismatch')
                p.write_bytes(data);self.calls+=1;self.bytes_fetched+=len(data)
                return data
            except Exception:
                if attempt==2:raise
                time.sleep(2*(attempt+1))
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        n=min(n,self.size-self.pos)
        if n<=0:return b''
        chunks=[];remaining=n
        while remaining:
            start=(self.pos//self.block)*self.block
            data=self._get(start);offset=self.pos-start
            part=data[offset:offset+remaining]
            if not part:raise RuntimeError('empty range')
            chunks.append(part);self.pos+=len(part);remaining-=len(part)
        return b''.join(chunks)
    def readinto(self,b):
        d=self.read(len(b));b[:len(d)]=d;return len(d)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('source',choices=tuple(SOURCES));ap.add_argument('--inspect',action='store_true');ap.add_argument('--fixed-root',type=Path,default=ROOT/'Data_S2/Data_S2');ap.add_argument('--hgnc',type=Path,default=HERE/'metadata/hgnc_complete_set.txt');a=ap.parse_args()
    src=SOURCES[a.source];name=NAMES[a.source]
    remote=RangeFile(src['url'],src['bytes'],HERE/'range_cache'/name)
    out=HERE/'metadata';out.mkdir(exist_ok=True)
    with h5py.File(remote,'r') as f:
        obs=f['obs']; cols=list(obs.keys())
        print(name,'obs columns',cols,flush=True)
        inspection={}
        for c in cols:
            item=obs[c]
            if isinstance(item,h5py.Group):
                inspection[c]={'type':'categorical','keys':list(item.keys())}
                if a.inspect and 'categories' in item:
                    ca=item['categories'][:]
                    inspection[c]['categories']=[x.decode() if isinstance(x,bytes) else str(x) for x in ca[:20]]
            else:inspection[c]={'type':'dataset','shape':item.shape,'dtype':str(item.dtype)}
        (out/f'{name}_obs_schema.json').write_text(json.dumps(inspection,indent=2)+'\n')
        if a.inspect:print(json.dumps(inspection,indent=2),flush=True)
        if a.inspect:return
        candidates=('perturbation','gene','gene_target','perturbation_name','target_gene')
        key=next((c for c in candidates if c in cols),None)
        if key is None:raise ValueError(f'No known perturbation column in {cols}')
        ob=obs[key]
        if isinstance(ob,h5py.Group):
            categories=ob['categories'][:];codes=ob['codes'][:]
            counts=np.bincount(codes[codes>=0],minlength=len(categories))
            labels=[x.decode() if isinstance(x,bytes) else str(x) for x in categories]
        else:
            labels,counts=np.unique(ob[:].astype(str),return_counts=True)
        online=np.load(a.fixed_root/f'caches/{name}/genes_online.npz',allow_pickle=False)
        eligible=set(online['pert_names'].tolist())
        # Use the exact HGNC table already registered for the fixed panels.
        hgnc=a.hgnc
        frozen_hash='806c55f9a3527fe220c9d99846677181534529f1231c76e97c015eaa51b96eed'
        if hashlib.sha256(hgnc.read_bytes()).hexdigest()!=frozen_hash:
            raise ValueError('HGNC table differs from the frozen source')
        with hgnc.open() as h:
            hr=list(csv.DictReader(h,delimiter='\t'))
        approved={r['symbol'] for r in hr if r['status']=='Approved'}
        previous={}
        for r in hr:
            if r['status']!='Approved':continue
            for old in r['prev_symbol'].split('|'):
                if old:previous.setdefault(old,set()).add(r['symbol'])
        mappings=[];grouped={}
        for label,count in zip(labels,counts):
            if label in approved:mapped,rule=label,'approved_exact'
            elif label in previous and len(previous[label])==1:mapped,rule=next(iter(previous[label])),'previous_unique'
            else:mapped,rule=label,'unmapped_retained_for_inventory'
            mappings.append({'source':name,'original_label':label,'mapped_label':mapped,'rule':rule,'original_observed_cells':int(count)})
            grouped[mapped]=grouped.get(mapped,0)+int(count)
        with (out/f'{name}_symbol_mapping.csv').open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=tuple(mappings[0]));w.writeheader();w.writerows(mappings)
        rows=[{'source':name,'candidate':label,'original_observed_cells':int(count),'in_frozen_candidate_pool':label in eligible} for label,count in sorted(grouped.items())]
        with (out/f'{name}_capture_counts.csv').open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=tuple(rows[0]));w.writeheader();w.writerows(rows)
        found={r['candidate'] for r in rows if r['in_frozen_candidate_pool']}
        if found!=eligible:raise ValueError(f'Candidate mapping mismatch {eligible-found}')
        provenance={'source_url':src['url'],'source_original_bytes':src['bytes'],'source_original_md5_as_registered':src['checksum'],'obs_column':key,'n_observed_cells':int(sum(counts)),'n_labels':len(labels),'eligible_candidates':len(eligible),'hgnc_table_sha256':frozen_hash,'metadata_sha256':hashlib.sha256((out/f'{name}_capture_counts.csv').read_bytes()).hexdigest(),'range_cache_bytes':sum(x.stat().st_size for x in remote.cache.glob('*.bin')),'bytes_fetched_this_run':remote.bytes_fetched,'range_calls_this_run':remote.calls,'statement':'Counts are original observed single-cell recoveries, not library input abundance or estimated per-guide causal efficiencies. Metadata-only range retrieval does not verify full-file MD5.'}
        (out/f'{name}_capture_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
        print(json.dumps(provenance),flush=True)

if __name__=='__main__':main()
