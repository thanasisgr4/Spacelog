"""Headless UI regression from source directory."""
from streamlit.testing.v1 import AppTest
app=AppTest.from_file('app.py',default_timeout=180).run()
assert not app.exception
for site,limit,expected in [(False,0.,[620]*4),(False,4.55,[620,620,540,620]),(True,0.,[665]*4)]:
    next(w for w in app.selectbox if w.label=='Terrain').select_index(int(site))
    app.number_input[4].set_value(limit)
    app.button[0].click().run()
    assert not app.exception and not app.error, (app.exception,app.error)
    values=app.dataframe[1].value.ready_kg.tolist()
    print(site,limit,values,flush=True)
    assert values==expected
