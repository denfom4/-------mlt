from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LOGS = ['GR','ILD_log10','DeltaPHI','PHIND','PE','NM_M','RELPOS']
NAMES = ['Песчаник','Крупнозернистый алевролит','Тонкозернистый алевролит','Алевролит / глинистый сланец','Мадстоун','Вакстоун','Доломит','Пакстоун / грейнстоун','Водорослевый баффлстоун']

def windows(frame, radius, strat=False):
    df = frame.copy()
    required = ['Well Name','Depth','Formation',*LOGS]
    if set(required)-set(df):
        raise ValueError('Нет столбцов: '+', '.join(sorted(set(required)-set(df))))
    if df[['Formation','Well Name']].isna().any().any():
        raise ValueError('Укажите скважину и пласт для каждой строки')
    for col in ['Depth',*LOGS]:
        df[col] = pd.to_numeric(df[col],errors='raise')
    if not np.isfinite(df[['Depth',*LOGS]].to_numpy()).all():
        raise ValueError('Требуются конечные значения глубины и всех семи признаков')
    df = df.reset_index(drop=True)
    out = np.empty((len(df),2*radius+1,len(LOGS)))
    for _,g in df.sort_values('Depth', kind='stable').groupby('Well Name'):
        cuts = g.Formation.ne(g.Formation.shift()) | g.Depth.diff().gt(.51)
        for _,seg in g.groupby(cuts.cumsum()):
            a = seg[LOGS].to_numpy()
            ix = np.arange(len(a))[:,None]+np.arange(-radius,radius+1)
            out[seg.index] = a[ix.clip(0,len(a)-1)]
    if strat:
        units = [a+" "+b for a in ["A1","B1","B2","B3","B4","B5","C"] for b in ["SH","LM"]]
        tags = (df.Formation.to_numpy()[:,None]==np.array(units)).astype(float)
        out = np.concatenate([out,np.repeat(tags[:,None,:],out.shape[1],axis=1)],axis=2)
    return out

def matrix(x):
    mid=x.shape[1]//2
    return np.column_stack([x[:,mid],x.mean(1),x.std(1),x[:,-1]-x[:,0],x[:,0],x[:,-1]])

class SequenceNet:
    """Shared convolutional filters or a tanh recurrent layer, trained end to end with Adam."""
    def __init__(self, kind, width, rate, epochs, weight):
        self.kind,self.width,self.rate,self.epochs,self.weight=kind,width,rate,epochs,weight

    def forward(self,x):
        w,b,r,v,c=self.params
        if self.kind=='CNN':
            z=np.concatenate([x[:,:-2],x[:,1:-1],x[:,2:]],axis=2)
            h=np.tanh(z@w+b)
            rep=h.reshape(len(h),-1)
        else:
            z=x
            prev=np.zeros((len(x),self.width))
            states=[]
            for t in range(x.shape[1]):
                prev=np.tanh(x[:,t]@w+prev@r+b)
                states.append(prev)
            h=np.stack(states,axis=1)
            rep=h[:,-1]
        return rep@v+c,(z,h,rep)

    def fit(self,x,y):
        rng=np.random.default_rng(66)
        self.mu=x.mean((0,1)); self.sd=x.std((0,1)).clip(.001)
        x=(x-self.mu)/self.sd
        y=np.asarray(y)-1
        freq=np.bincount(y,minlength=9).clip(1)
        weights=(len(y)/(9*freq))**self.weight
        n,t,d=x.shape
        conv=self.kind=='CNN'; h=self.width
        def init(a,b): return rng.normal(0,1/np.sqrt(a),(a,b))
        self.params=[init(d*(3 if conv else 1),h),np.zeros(h),init(h,h)*.6,init(h*(t-2 if conv else 1),9),np.zeros(9)]
        m=[np.zeros_like(p) for p in self.params]; s=[i.copy() for i in m]; step=0
        for epoch in range(self.epochs):
            for ix in np.array_split(rng.permutation(n),max(1,n//96)):
                logits,(z,states,rep)=self.forward(x[ix])
                p=np.exp(logits-logits.max(1,keepdims=True)); p/=p.sum(1,keepdims=True)
                p[np.arange(len(ix)),y[ix]]-=1; p*=weights[y[ix],None]/len(ix)
                gw,gb,gr=[np.zeros_like(a) for a in self.params[:3]]
                dh=p@self.params[3].T
                if conv:
                    delta=dh.reshape(states.shape)*(1-states**2)
                    gw=z.reshape(-1,z.shape[2]).T@delta.reshape(-1,h); gb=delta.sum((0,1))
                else:
                    for j in reversed(range(t)):
                        delta=dh*(1-states[:,j]**2)
                        gw+=z[:,j].T@delta; gb+=delta.sum(0)
                        if j: gr+=states[:,j-1].T@delta
                        dh=delta@self.params[2].T
                step+=1
                for k,g in enumerate([gw,gb,gr,rep.T@p,p.sum(0)]):
                    m[k]=.9*m[k]+.1*g; s[k]=.999*s[k]+.001*g*g
                    self.params[k]-=self.rate*m[k]/(1-.9**step)/(np.sqrt(s[k]/(1-.999**step))+1e-8)
        return self

    def predict(self,x):
        return self.forward((x-self.mu)/self.sd)[0].argmax(1)+1
