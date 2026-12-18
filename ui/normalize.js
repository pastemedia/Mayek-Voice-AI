'use strict';
const M_DIGITS=['শূন্য','অমা','অনী','অহুম','মরি','মঙা','তরুক','তরেৎ','নিপান','মাপল'];
const M_TENS=['','তরা','কুন','কুনথ্রা','নিফু','য়াংখৈ','হুম্ফু','হুম্দ্রা','মরিফু','মৌদ্রা'];
const M_UNITS=['','মাথোই','নিথোই','হুমদোই','মরি','মঙা','তরুক','তরেৎ','নিপান','মাপল'];
function manipuriUnder100(n){
  if(n<10)return M_DIGITS[n];
  const t=Math.floor(n/10),u=n%10;
  return u?M_TENS[t]+' '+M_UNITS[u]:M_TENS[t];
}
function manipuriNumber(raw){
  if(raw.length>7||(raw.length>1&&raw[0]==='0'))
    return [...raw].map(d=>M_DIGITS[d]).join(' ');
  let n=Number(raw);
  if(!n)return M_DIGITS[0];
  const parts=[];
  if(n>=100000){parts.push('লাখ '+manipuriUnder100(Math.floor(n/100000)));n%=100000}
  if(n>=1000){parts.push('লিশিং '+manipuriUnder100(Math.floor(n/1000)));n%=1000}
  if(n>=100){parts.push('চা '+M_DIGITS[Math.floor(n/100)]);n%=100}
  if(n>0)parts.push(manipuriUnder100(n));
  return parts.join(' ');
}
function prepare(text, dict) {
  let s=text.normalize('NFC');
  for(const [a,b] of Object.entries(dict).sort((a,b)=>b[0].length-a[0].length))
    if(a)s=s.replaceAll(a,b);
  s=latinToMayek(s).replace(/[꯰-꯹꯫꯬]/g,c=>M_PUNCT[c]).replace(/[ꯀ-ꯪ꯭]+/g,word=>
    typeof adaptedScript==='function'?adaptedScript(word,'bengali'):mayekToBengali(word)).normalize('NFC')
    .replace(/য়/g,'য়').replace(/[।॥৷]/g,'.').replace(/[—–]/g,',')
    .replace(/[০-৯]/g,c=>String(c.charCodeAt(0)-2534))
    .replace(/(?<=\d),(?=\d{2,3}(?:,\d{2,3})*\b)/g,'')
    .replace(/(\d+)\s*%/g,'চাদা $1')
    .replace(/(\d)[./-](?=\d)/g,'$1, ')
    .replace(/\d+/g,manipuriNumber)
    .replace(/[“”‘’"\u200b-\u200d]/g,'').replace(/[ \t]+/g,' ').trim();
  return s;
}
function segments(s) {
  const parts=[];
  function pushClause(phrase){
    let line='';
    for(const word of phrase.trim().split(/\s+/)){
      if(word.length>100) throw Error('Add spaces to words longer than 100 characters.');
      if(line && line.length+word.length>99){parts.push(line);line=''}
      line=(line+' '+word).trim();
    }
    if(line)parts.push(line);
  }
  for(const phrase of s.match(/[^.!?;\n]+[.!?;\n]*/g)||[]){
    const trimmed=phrase.trim();
    if(trimmed.length>45&&trimmed.includes(',')){
      const subs=trimmed.match(/[^,]+,?/g)||[trimmed];
      let acc='';
      for(const sub of subs){
        const next=(acc?acc+' ':'')+sub.trim();
        if(acc&&acc.length>=12&&next.length>45){pushClause(acc);acc=sub.trim()}
        else acc=next;
      }
      if(acc)pushClause(acc);
    }else pushClause(trimmed);
  }
  return parts;
}
