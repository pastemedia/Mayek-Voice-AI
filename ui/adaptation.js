'use strict';
// Keep spelling evidence separate from the recognizer's original text.
const SPELL_WINDOWS=[[0,0],[1,0],[0,1],[1,1],[2,0],[0,2],[2,1],[1,2],[2,2],[3,1],[1,3]];
function spellingKeys(word,i) {
  const w='^'+word+'$', keys=[];
  for(const [l,r] of SPELL_WINDOWS){
    if(i+1>=l&&i+1+r<w.length)keys.push(l+':'+w.slice(i+1-l,i+2+r));
  }
  return keys;
}
function spellWord(w,model){
  if(!model||!w)return w;
  if(model.lexicon[w])return model.lexicon[w];
  const padded='^'+w+'$', rules=model.rules, len=padded.length;
  let out='';
  for(let i=0;i<w.length;i++){
    let score=-1,value=w[i];
    const p=i+1;
    for(let j=0;j<SPELL_WINDOWS.length;j++){
      const l=SPELL_WINDOWS[j][0],r=SPELL_WINDOWS[j][1];
      if(p>=l&&p+r<len){
        const rule=rules[l+':'+padded.slice(p-l,p+1+r)];
        if(rule&&rule[1]>score){score=rule[1];value=rule[0]}
      }
    }
    out+=value;
  }
  return out||w;
}
function adaptedScript(text,script){
  const base=renderScript(text,script);
  return script==='bengali'&&typeof acousticFit!=='undefined'?
    base.replace(/[\u0980-\u09ff]+/g,w=>spellWord(w.normalize('NFC'),acousticFit)):base;
}
// Find short reviewed spans, including joins and splits. Do not align unrelated words by index.
function corrections(a,b){
  const src=words(a),dst=words(b),n=src.length,m=dst.length;
  if(!n||!m||Math.max(n,m)>120)return [];
  const dp=Array.from({length:n+1},()=>new Uint16Array(m+1));
  for(let i=n-1;i>=0;i--)for(let j=m-1;j>=0;j--)
    dp[i][j]=src[i]===dst[j]?1+dp[i+1][j+1]:Math.max(dp[i+1][j],dp[i][j+1]);
  const spans=[];
  let i=0,j=0,si=0,sj=0;
  function add(){
    if(i>si&&j>sj&&i-si<=3&&j-sj<=3){
      spans.push({from:src.slice(si,i).join(' '),to:dst.slice(sj,j).join(' '),left:src[si-1],right:src[i]});
    }
  }
  while(i<n&&j<m){
    if(src[i]===dst[j]){add();si=++i;sj=++j}
    else if(dp[i+1][j]>=dp[i][j+1])i++;
    else j++;
  }
  i=n;j=m;add();return spans;
}
function phraseMemory(events){
  const counts=new Map(),rules=new Map();
  function add(key,to){
    const votes=counts.get(key)||new Map();
    votes.set(to,(votes.get(to)||0)+1);counts.set(key,votes);
  }
  for(const e of events)if(e.type==='review'){
    for(const {from,to,left,right} of corrections(e.phraseFrom??e.from,e.to)){
      add(from,to);
      if(left)add(left+' '+from,left+' '+to);
      if(right)add(from+' '+right,to+' '+right);
    }
    const a=words(e.to);
    for(let i=0;i<a.length;i++)for(let k=1;k<=4&&i+k<=a.length;k++){
      const v=a.slice(i,i+k).join(' ');add(v,v);
    }
  }
  for(const [key,votes] of counts){
    const [to,count]=[...votes][0];
    if(votes.size===1&&key!==to&&count>=2)rules.set(key,to);
  }
  return rules;
}
function applyPhrases(text,rules){
  const a=words(text),out=[];
  for(let i=0;i<a.length;){
    let size=Math.min(4,a.length-i),replacement;
    while(size>0){
      replacement=rules.get(a.slice(i,i+size).join(' '));
      if(replacement)break;
      size--;
    }
    out.push(replacement||a[i]);i+=size||1;
  }
  return out.join(' ');
}
