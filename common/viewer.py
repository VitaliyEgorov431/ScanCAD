from pathlib import Path
import base64, json, sys


def uri(p):
    t = "png" if p.suffix == ".png" else "svg+xml"
    return "data:image/" + t + ";base64," + base64.b64encode(p.read_bytes()).decode()


tiles = {}
for k, title, start in [
    ("hospital", "St. Elizabeths · центральное крыло", "drawing"),
    ("Carcur", "Carcur Park · весь план", "walls"),
    ("lower", "Carcur Park · коридор", "solid-auto"),
    ("right", "Carcur Park · окно", "solid-auto"),
    ("10624", "CubiCasa · 10624", "drawing"),
    ("p19", "CubiCasa · p19", "solid-auto"),
]:
    p = Path("results") / k
    tiles[title] = dict(
        start=start,
        scan=uri(p / "scan.png"),
        vectors={s.stem: uri(s) for s in sorted(p.glob("*.svg"))},
        ref=json.loads((p / "reference.json").read_bytes())
        if (p / "reference.json").exists()
        else None,
    )
html = """<!doctype html><html lang="ru"><meta charset="utf-8"><title>Проверка векторизации</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#18394b;background:#e6edf0;font:15px system-ui;height:100vh;display:flex;flex-direction:column}
header{background:#163648;color:white;padding:14px 20px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
select,button,a{padding:7px;border-radius:6px;font:inherit;border:1px solid #93a6ad;background:white;color:#193e56}a{text-decoration:none}label{display:flex;align-items:center;gap:6px}
aside{padding:9px 20px;background:white}main{flex:1;overflow:auto;padding:14px}section{margin:auto;position:relative;background:white;box-shadow:0 2px 10px #142b4522}
img{width:100%;display:block}#vec,#box{position:absolute;top:0;left:0}#box{outline:2px dashed #c85638}
</style>
<header><strong>Проверка векторизации</strong><select id="plan"></select><select id="mode"></select>
<label>Скан <input id="opacity" type="range" min="0" max="100" value="0"></label>
<label><input id="show" type="checkbox" checked>Вектор</label>
<label>Масштаб <select id="zoom"><option value="0">Вписать</option><option value=".5">50%</option><option value="1">100%</option><option value="2">200%</option></select></label>
<a id="download">Скачать SVG</a></header>
<aside id="legend"></aside>
<main id="stage"><section id="sheet"><img id="scan"><img id="vec"><div id="box" hidden></div></section></main>
<script>
const tiles=DATA;
const byId=id=>document.getElementById(id);
const [plan,mode,opacity,show,zoom,downloadLink,legend,stage,sheet,scan,vec,box]=['plan','mode','opacity','show','zoom','download','legend','stage','sheet','scan','vec','box'].map(byId);
const labels={hybrid:'Объединение · эксперимент',guarded:'Ранняя карта с защитой окон',drawing:'Рисунок без мелких штрихов',strokes:'Исходные штрихи',walls:'Границы залитых областей',overview:'Ранняя карта поверх линий',proposals:'Предложения для Т-стыков',solid:'Залитые области',early:'Ранняя карта',final:'Финальные контуры',geometry:'Геометрия',auto:'автопоиск проёмов',known:'известные проёмы',unprotected:'без защиты проёмов'};
function fit(){
 const w=scan.naturalWidth,h=scan.naturalHeight;if(!w)return;
 const f=Number(zoom.value)||Math.min((stage.clientWidth-30)/w,(stage.clientHeight-30)/h);
 sheet.style.width=(w*f)+'px';
 const ref=tiles[plan.value].ref;box.hidden=!ref;
 if(ref)Object.assign(box.style,{top:256*f+'px',left:256*f+'px',width:ref.size[0]*f+'px',height:ref.size[1]*f+'px'});
}
function paint(){
 const k=mode.value,t=tiles[plan.value];
 downloadLink.href=vec.src=t.vectors[k];downloadLink.download=plan.value+'-'+k+'.svg';
 legend.textContent=(k==='hybrid'?'Синий — залитые стены. Красный — добавления по штрихам. Бирюзовый — возможные окна.': ['drawing','strokes'].includes(k)?'Штрихи без классификации. Дуги представлены отрезками.':k==='proposals'?'Серый — исходный граф после соединений. Оранжевый — Хаф. Фиолетовый — короткие ветви.':'Синий — предполагаемые грани. Бирюзовый — окно. Оранжевый — дверь или разрыв. Фиолетовый — проход. Серый — фоновые штрихи.')+(t.ref?' Пунктиром отмечена зона разметки.':'');
 fit();
}
function choose(){
 const t=tiles[plan.value];mode.replaceChildren();
 for(const k of Object.keys(t.vectors))mode.add(new Option(k.split('-').map(x=>labels[x]||x).join(' · '),k));
 mode.value=t.start;scan.src=t.scan;zoom.value='0';stage.scrollTo(0,0);paint();
}
for(const name of Object.keys(tiles))plan.add(new Option(name,name));
plan.onchange=choose;mode.onchange=paint;scan.onload=zoom.onchange=window.onresize=fit;
opacity.oninput=()=>scan.style.opacity=opacity.value/100;
show.onchange=()=>{vec.style.display=show.checked?'block':'none';if(!show.checked&&+opacity.value===0){opacity.value=100;opacity.oninput()}};
opacity.oninput();choose();
</script></html>"""
Path(sys.argv[1]).write_text(html.replace("DATA", json.dumps(tiles)), encoding="utf8")
