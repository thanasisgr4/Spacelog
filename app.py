"""Local Streamlit workbench for LCR-O research studies."""
import io,json,zipfile,hashlib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import asdict
from lcr_o.study import surface,compare,RouteScenario,default_manifest_v03
from experiment07 import environment

st.set_page_config(page_title='LCR-O · Surface logistics',layout='wide')
st.caption('LCR-O    /    RESEARCH EDITION    /    0.8.0')
st.title('Which cargo is ready at use time?')
st.write('All operating conditions are hypothetical. Ready means the plan meets an exposure budget. It does not certify thermal or mobility safety.')
with st.sidebar:
    st.header('Study inputs')
    site=st.selectbox('Terrain',['Synthetic · 50 m','Site01 · 5 m'])!='Synthetic · 50 m'
    if site: st.warning('NASA crop, hypothetical nodes. Slope RMS reconstruction misses the 0.2° tolerance. Different map scales change distances.')
    file=st.file_uploader('Manifest CSV',type='csv')
    st.download_button('Sample manifest',default_manifest_v03().to_csv(index=False),'manifest.csv')
    objective=st.radio('Primary objective',['mass','priority'])
    rovers=st.number_input('Rovers',1,5,1)
    payload=st.number_input('Payload per rover · kg',1,5000,600)
    stage=st.number_input('Staging · kg',0,5000,500)
    dest=st.number_input('Each destination · kg',0,5000,450)
    budget=st.number_input('Energy proxy cap · kWh (0 disables)',0.,1000.,0.,.05)
    reduction=st.checkbox('Reduced power from hour 24 to 72',True)
    outage=st.slider('Node outage assumption',0.,1.,.15,.01)
    fault=st.slider('Sortie fault assumption',0.,1.,.04,.01)
    n=st.select_slider('Common draws',[50,100,500,1000],value=500)
    run=st.button('Compare four policies',type='primary')
try:
    if file and file.size>100000: raise ValueError('Manifest too large')
    m=pd.read_csv(file,dtype={'cargo_id':str,'destination':str}) if file else default_manifest_v03()
    s=RouteScenario(objective=objective,rover_count=rovers,rover_capacity_kg=payload,staging_capacity_kg=stage,destination_capacity_kg_per_node=dest,energy_budget_kwh=budget or None,power_reduction_duration_h=48 if reduction else 0)
    config=dict(terrain=site,scenario=asdict(s),outage=outage,fault=fault,n=n,seed=701,environment=environment())
    fingerprint=hashlib.sha256((json.dumps(config)+m.to_csv(index=False)).encode()).hexdigest()
    with st.expander('Manifest',expanded=not run and 'study' not in st.session_state): st.dataframe(m)
    if run:
        with st.spinner('Routing, scheduling and checking each plan'):
            st.session_state.study=(fingerprint,compare(m,s,surface(site),n,701,outage,fault))
    if 'study' not in st.session_state or st.session_state.study[0]!=fingerprint:
        st.info('Choose Compare four policies to calculate this configuration.')
        st.stop()
    routes,results=st.session_state.study[1]
except Exception as error:
    st.error(str(error))
    st.stop()
summary=pd.DataFrame([v[0] for v in results.values()])
st.subheader('Plan and stress comparison')
st.dataframe(summary,hide_index=True)
st.caption('ready_kg is planned mass. mean_kg averages the common stress draws. Energy covers outbound load and conditioning only. Buffered uses a slope RMS margin. Joint allows either route.')
if any(v[0]['optimal'] is False for v in results.values()): st.warning('At least one solver stage did not establish optimality.')
choice=st.selectbox('Inspect policy',list(results),index=1)
_,plan,trials,cargo,meta=results[choice]
left,right=st.columns([1,1.3])
with left:
    fig,ax=plt.subplots(figsize=(6,5))
    im=ax.imshow(surface(site).slope_deg,cmap='cividis')
    fig.colorbar(im,label='Slope (°)',shrink=.75)
    for i in plan.query("status=='READY'").itertuples():
        r=next(a for a in routes[i.cargo_id] if a['route_id']==i.route_id)
        y,x=np.array(r['path_rc']).T
        ax.plot(x,y,lw=2,label=i.cargo_id)
        ax.scatter(x[-1],y[-1],s=22,color='white')
    if ax.lines: ax.legend(fontsize=7)
    ax.set(xlabel='Window column',ylabel='Window row')
    st.pyplot(fig)
    plt.close(fig)
with right:
    st.write('Scheduled trips and powered intervals')
    st.dataframe(plan)
    st.write('Readiness under assumed disruptions')
    st.dataframe(cargo)
with st.expander('Solver record'): st.json(meta)
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('config.json',json.dumps(config,indent=2))
    z.writestr('manifest.csv',m.to_csv(index=False))
    z.writestr('summary.csv',summary.to_csv(index=False))
    z.writestr('routes.json',json.dumps(routes,default=float))
    for key,(_,plan,trials,cargo,meta) in results.items():
        z.writestr(key+'/solver.json',json.dumps(meta,default=float))
        for name,data in [('plan',plan),('trials',trials),('cargo',cargo)]: z.writestr(key+'/'+name+'.csv',data.to_csv(index=False))
st.download_button('Export study archive',buf.getvalue(),'study.zip')
