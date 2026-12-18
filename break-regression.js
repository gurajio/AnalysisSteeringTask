if (breakPage) {
  const metric = inverseBreakPage ? '1/TPe' : 'MT';
  $('regressionMetric').value = metric;
  document.querySelector('header small').textContent = 'STEERING LAB / BREAK RECOVERY';
  const title = document.querySelector('h1');
  title.textContent = metric + ' ｜ 習熟と休憩後の回復';
  document.title = 'Steering Lab — ' + title.textContent;
  title.nextElementSibling.textContent = 'practice 1〜400試行 ｜ 20式で条件を比較 ｜ 休憩後の100試行を順に保留';
  const link = $(inverseBreakPage ? 'inverseBreakLink' : 'breakLink');
  link.href = '/regression';
  link.textContent = '通常の回帰へ';
  if (inverseBreakPage) {
    title.nextElementSibling.textContent += ' ｜ 各試行の 1/TPe（秒）を参加者内で集計し、条件平均では参加者を等重みで平均します。';
  }
  $('mode').value = 'mean';
  $('trialEnd').value = '400';
  for (const id of ['regressionMetric','phase','bin','curveModel','aBound','mtOutlier','excludeBoundaryTrials']) {
    $(id).closest('label').style.display = 'none';
  }
  $('trialStart').closest('fieldset').style.display = 'none';
  document.querySelector('aside > p.muted').textContent = 'MT外れ値・境界周辺の除外なし。元の試行番号ごとに推定します。個人別の比較は人数に応じて時間がかかります。';
  $('result').firstElementChild.textContent = '「回帰を更新」で条件別の比較表、回帰図、休憩後の残差を表示します。';
}

function describeModel(key) {
  const i = Number(key.slice(1));
  if(i===19) return 'a + b exp(−cn) × (1 + d exp(−fk))';
  if(i===20) return 'a + b exp(−cn) + d exp(−ck)';
  const base = i%2 ? 'a + b exp(−cn)' : 'a + b(n+1)⁻ᶜ';
  if(i<3) return base;
  const term = ['d exp(−fk)','d(k+1)⁻ᶠ','d max(0, 1−fk)','d 𝟙[k<f]'][Math.floor((i-3)/4)];
  return (i-3)%4<2 ? base+' + '+term : '('+base+') × (1 + '+term+')';
}

function renderBreaks(r) {
  const unit=inverseBreakPage?'s':'ms';
  const metric=r.options.regressionMetric;
  const root=$('result');
  root.replaceChildren(errorReport(r));
  root.classList.remove('stale');
  if(!r.diagnostics.length) return;
  const panel=node('section',undefined,'panel break-models');
  const jump=node('select'), sections=new Map();
  jump.setAttribute('aria-label','モデル式に移動');
  jump.add(new Option('モデル式に移動…',''));
  const label=d=>d.condition==='C2+C3'?'C2・C3平均':d.condition+' ｜ '+(d.participant==='Mean'?'条件平均':'参加者 '+d.participant);
  const heading=node('div',undefined,'chart-head');
  heading.append(node('h2','モデル式ごとの条件比較'),jump);
  panel.append(heading,node('p','式を開くと、条件別の適合度・係数・回帰図を比較できます。複数の式を同時に開けます。'));
  if(r.diagnostics.some(d=>d.condition==='C2+C3')){
    panel.append(node('p','C2・C3平均は、各試行で両条件の有効な参加者を等重みで平均し、その推移に直接回帰した結果です。表とランキングにのみ表示します。','muted'));
  }
  const rankings=r.diagnostics.map((d,i)=>Object.values(r.regressionFits)
    .map(rows=>rows[i]).filter(f=>Number.isFinite(f.adjusted))
    .sort((a,b)=>b.adjusted-a.adjusted));
  const ranks=table(['順位',...r.diagnostics.map(label)],Array.from(
    {length:Math.max(...rankings.map(list=>list.length))},(_,i)=>[i+1,...rankings.map(()=>'—')]));
  ranks.classList.add('break-ranks');
  ranks.querySelectorAll('tr:not(:first-child)').forEach((tr,i)=>{
    rankings.forEach((list,j)=>{
      const fit=list[i];
      if(!fit)return;
      const button=node('button');
      button.append(node('strong',fit.model),node('span',fit.adjusted.toFixed(6)));
      button.title=describeModel(fit.model);
      button.onclick=()=>openModel(fit.model);
      tr.cells[j+1].replaceChildren(button);
    });
  });
  panel.append(node('h3','調整済み R² ランキング'),
    node('p','各列を値の高い順に表示します。式を選ぶと比較表と図に移動します。算出できない式は順位から除外します。','muted'),ranks);
  const winners=node('details');
  winners.append(node('summary','各系列の最小 CV RMSE（M1〜M20）'));
  r.diagnostics.forEach((d,i)=>{
    const best=Object.values(r.regressionFits).map(rows=>rows[i]).filter(f=>f.cv!=null).sort((a,b)=>a.cv-b.cv)[0];
    if(!best){winners.append(node('span',label(d)+'　3分割CV不可'));return}
    const button=node('button',label(d)+'　'+best.model+'　'+fmt(best.cv)+' '+unit);
    button.onclick=()=>openModel(best.model);
    winners.append(button);
  });
  panel.append(winners);
  root.append(panel);
  function openModel(key){
    const section=sections.get(key);
    if(!section)return;
    section.open=true;
    section.scrollIntoView({block:'start'});
    section.querySelector('summary').focus({preventScroll:true});
    jump.value='';
  }
  jump.onchange=()=>openModel(jump.value);
  function conditionTable(headers,rows){
    const box=table(['条件',...headers],rows);
    box.querySelectorAll('td:first-child').forEach((cell,i)=>{
      cell.dataset.condition=r.diagnostics[i].condition;
    });
    return box;
  }
  for(const [key,fits] of Object.entries(r.regressionFits)){
    const section=node('details',undefined,'break-model');
    const title=node('summary');
    title.append(node('strong',key),node('span',metric+' = '+describeModel(key),'formula'));
    section.append(title);
    sections.set(key,section);
    jump.add(new Option(key+'　'+describeModel(key),key));
    const individual=r.options.mode==='individual';
    const id=f=>f.condition==='C2+C3'?'C2・C3平均':individual?f.condition+' · '+f.participant:f.condition;
    section.append(conditionTable(['CV RMSE ('+unit+')','RMSE ('+unit+')','調整済 R²','AICc','R²','点数','状態'],
      fits.map(f=>[id(f),...[f.cv,f.rmse,f.adjusted,f.aicc,f.r2].map(fmt),f.points,f.warning||'収束'])));
    section.append(node('h3','推定係数と保留区間別 RMSE（'+unit+'）'),
      conditionTable(['a','b','c','d','f','101–200','201–300','301–400'],
        fits.map(f=>[id(f),...Array.from({length:5},(_,j)=>fmt(f.params?.[j])),...[0,1,2].map(j=>fmt(f.folds?.[j]))])));
    const chartKey='break_'+key;
    if(r.charts[chartKey]){
      const chart=node('div',undefined,'chart'), bar=node('div',undefined,'chart-head');
      const save=node('button','PNGを保存'), status=node('p','','muted'), img=node('img');
      img.alt=key+'　'+describeModel(key)+'　選択系列の観測値と回帰曲線';
      status.setAttribute('role','status');
      bar.append(node('h3','観測値と回帰曲線'),save);
      chart.append(bar,status,img);
      section.append(chart);
      section.ontoggle=()=>{
        if(section.open&&!img.hasAttribute('src'))img.src='data:image/png;base64,'+r.charts[chartKey];
      };
      save.onclick=async()=>{
        save.disabled=true;
        try{status.textContent=(await api('/api/save',{token:r.token,key:chartKey})).path}
        catch(e){status.textContent=e.message}
        finally{save.disabled=false}
      };
    }else section.append(node('p','推定できた系列がありません。'));
    panel.append(section);
    section.open=sections.size===1;
  }
  const details=node('details',undefined,'panel'), residual=node('div'), pick=node('select');
  pick.setAttribute('aria-label','残差の対象');
  r.diagnostics.forEach((d,i)=>pick.add(new Option(label(d),i)));
  details.append(node('summary','長期習熟モデルの残差と回復関数の推定'),pick,residual);
  root.append(details);
  function refresh(){
    const d=r.diagnostics[Number(pick.value)];
    residual.replaceChildren(node('p',label(d)+'　休憩後の '+metric+' の観測値 − 習熟のみの予測値。各 k の有効点数で重み付けして回復関数を推定しています。'));
    const names={exp:'指数',power:'べき乗',linear:'線形',step:'ステップ'};
    for(const diag of d.baselines){
      residual.append(node('h3',diag.base==='exp'?'M1 指数習熟':'M2 べき乗習熟'),
        table(['回復関数','d ('+unit+')','f','残差平均への RMSE ('+unit+')'],Object.entries(names).map(([s,name])=>{
          const c=diag.curves[s];return [name,fmt(c?.d),fmt(c?.f),fmt(c?.rmse)]})));
      const list=node('details');
      list.append(node('summary','k 別の平均残差'),table(['k','有効点数','平均残差 ('+unit+')'],diag.k.map((k,j)=>[k,diag.count[j],fmt(diag.residual[j])])));
      residual.append(list);
    }
  }
  pick.onchange=refresh;
  refresh();
  const notes=node('details',undefined,'panel');
  notes.append(node('summary','式と評価指標の読み方'),
    node('p','n は元の試行番号です。M1〜M20では最初の100試行は休憩項が0、101・201・301試行目で k=0 に戻ります。a・b と加算型の d の単位は '+unit+'、乗算型の d は比率です。M19 は未習熟量に比例し、M20 は速度 c を共有します。'),
    node('p','a, b, d は非負。指数・べき乗の速度はそれぞれ 0.000001〜5、0.001〜5、線形の f は 0.000001〜1、ステップは 1〜100 の整数です。制約境界や係数の不安定性に注意してください。'),
    node('p','M1〜M20では休憩後の各100試行を順に外して再推定し、全保留点の二乗誤差平均の平方根を CV RMSE とします。表の3区間は各保留区間の RMSE（'+unit+'）です。未来の試行も学習に使うため、将来予測の評価とは異なります。'),
    node('p','ほかの指標は全有効点で推定。調整済 R² の残差自由度は点数−平均関数の係数数。AICc は誤差分散も1係数に含め、共通定数を省略。ステップの閾値も1係数とした近似値です。各条件・各参加者の同じ観測値の中で比較してください。'));
  const excluded=node('details',undefined,'panel');
  excluded.append(node('summary','除外した試行（'+r.excluded.length+'件）'));
  excluded.ontoggle=()=>{if(excluded.open && excluded.children.length===1)excluded.append(table(['参加者','条件','試行','試み','理由','出典','行'],r.excluded.map(e=>[e.participant,e.condition,e.n,e.attempt,e.reason,e.source,e.line])))};
  root.append(notes,excluded);
}
